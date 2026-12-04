namespace Emplaca.Core;

/// <summary>
/// Syntactic decoder: given per-position character distributions from any recognizer, finds the most
/// likely valid Brazilian plate by restricting each position to letters or digits according to each
/// <see cref="PlateFormat"/>, then ranking formats by joint probability.
/// </summary>
/// <remarks>
/// Positions are treated as independent, so for each format the per-position argmax over the allowed
/// symbols is the exact maximum-likelihood plate for that format.
/// </remarks>
public sealed class PlateDecoder
{
    // Floor applied before taking logs so impossible symbols still yield a finite, very low score.
    private const double ProbabilityFloor = 1e-9;

    private readonly PlateDecoderOptions _options;

    /// <summary>Creates a decoder with the given options (or defaults).</summary>
    public PlateDecoder(PlateDecoderOptions? options = null)
    {
        _options = options ?? new PlateDecoderOptions();
        if (_options.Formats.Count == 0) throw new ArgumentException("At least one plate format must be enabled.", nameof(options));
    }

    /// <summary>
    /// Decodes plain text from an OCR engine that does not expose probabilities.
    /// Separators are ignored and letter/digit confusions are resolved with <see cref="PlateDecoderOptions.Confusions"/>.
    /// </summary>
    public PlateDecodeResult Decode(string rawText)
    {
        ArgumentNullException.ThrowIfNull(rawText);
        var normalized = LicensePlate.Normalize(rawText);
        var positions = new CharDistribution[normalized.Length];
        for (var i = 0; i < normalized.Length; i++)
        {
            positions[i] = CharDistribution.FromObserved(normalized[i], _options.Confusions);
        }
        return Decode(positions);
    }

    /// <summary>Decodes one distribution per plate position (exactly <see cref="PlateFormats.Length"/>).</summary>
    public PlateDecodeResult Decode(IReadOnlyList<CharDistribution> positions)
    {
        ArgumentNullException.ThrowIfNull(positions);
        if (positions.Count != PlateFormats.Length) return PlateDecodeResult.Failed(DecodeStatus.WrongLength);

        var candidates = new List<PlateCandidate>(_options.Formats.Count);
        foreach (var format in _options.Formats)
        {
            var candidate = DecodeAs(positions, format);
            if (candidate.MinCharConfidence >= _options.MinCharConfidence) candidates.Add(candidate);
        }

        if (candidates.Count == 0) return PlateDecodeResult.Failed(DecodeStatus.NoValidFormat);

        candidates.Sort(static (a, b) => b.LogScore.CompareTo(a.LogScore));
        return PlateDecodeResult.FromCandidates(candidates);
    }

    private static PlateCandidate DecodeAs(IReadOnlyList<CharDistribution> positions, PlateFormat format)
    {
        var slots = PlateFormats.SlotsOf(format);
        Span<char> chars = stackalloc char[PlateFormats.Length];
        var confidences = new float[PlateFormats.Length];
        var corrected = new List<int>();
        var logScore = 0.0;

        for (var i = 0; i < PlateFormats.Length; i++)
        {
            var distribution = positions[i] ?? throw new ArgumentException($"Position {i} is null.", nameof(positions));
            var (symbol, probability) = distribution.BestIn(slots[i]);
            chars[i] = symbol;
            confidences[i] = probability;
            logScore += Math.Log(Math.Max(probability, ProbabilityFloor));
            if (distribution.Best().Symbol != symbol) corrected.Add(i);
        }

        var plate = LicensePlate.CreateUnchecked(new string(chars), format);
        return new PlateCandidate(plate, logScore, confidences, corrected);
    }
}

/// <summary>Options for <see cref="PlateDecoder"/>.</summary>
public sealed record PlateDecoderOptions
{
    /// <summary>Formats considered during decoding. Defaults to all supported formats.</summary>
    public IReadOnlyList<PlateFormat> Formats { get; init; } = PlateFormats.All;

    /// <summary>Confusions used when decoding plain text. Defaults to <see cref="ConfusionTable.Default"/>.</summary>
    public ConfusionTable Confusions { get; init; } = ConfusionTable.Default;

    /// <summary>
    /// Candidates where any position's chosen symbol has a lower probability than this are discarded.
    /// Defaults to 0.001, which rejects substitutions not backed by the recognizer or the confusion table.
    /// </summary>
    public float MinCharConfidence { get; init; } = 0.001f;
}

/// <summary>Outcome category of a decode call.</summary>
public enum DecodeStatus
{
    /// <summary>A plate was decoded.</summary>
    Success,

    /// <summary>The input did not have exactly 7 positions.</summary>
    WrongLength,

    /// <summary>No enabled format could be satisfied with sufficient per-character confidence.</summary>
    NoValidFormat,
}

/// <summary>A decoded plate under one specific format.</summary>
/// <param name="Plate">The plate text and format.</param>
/// <param name="LogScore">Sum of log-probabilities of the chosen symbols (natural log).</param>
/// <param name="CharConfidences">Probability of the chosen symbol at each position.</param>
/// <param name="CorrectedPositions">Positions where the format constraint overrode the recognizer's top symbol.</param>
public sealed record PlateCandidate(
    LicensePlate Plate,
    double LogScore,
    IReadOnlyList<float> CharConfidences,
    IReadOnlyList<int> CorrectedPositions)
{
    /// <summary>Joint probability of the plate text under this format (product of <see cref="CharConfidences"/>).</summary>
    public double JointProbability => Math.Exp(LogScore);

    /// <summary>Lowest per-character probability — the weakest link of the reading.</summary>
    public float MinCharConfidence => CharConfidences.Min();
}

/// <summary>Result of <see cref="PlateDecoder.Decode(IReadOnlyList{CharDistribution})"/>.</summary>
public sealed class PlateDecodeResult
{
    private PlateDecodeResult(DecodeStatus status, IReadOnlyList<PlateCandidate> candidates)
    {
        Status = status;
        Candidates = candidates;
    }

    /// <summary>Outcome category.</summary>
    public DecodeStatus Status { get; }

    /// <summary>True when <see cref="Status"/> is <see cref="DecodeStatus.Success"/>.</summary>
    public bool IsSuccess => Status == DecodeStatus.Success;

    /// <summary>One candidate per surviving format, best first. Empty on failure.</summary>
    public IReadOnlyList<PlateCandidate> Candidates { get; }

    /// <summary>The best candidate, or null on failure.</summary>
    public PlateCandidate? Best => Candidates.Count > 0 ? Candidates[0] : null;

    /// <summary>The best plate, or null on failure.</summary>
    public LicensePlate? Plate => Best?.Plate;

    /// <summary>
    /// Posterior probability of the best candidate's format relative to the other surviving candidates
    /// (softmax over log-scores). 1.0 when only one format survives.
    /// </summary>
    public double FormatConfidence { get; private init; }

    internal static PlateDecodeResult Failed(DecodeStatus status) => new(status, []);

    internal static PlateDecodeResult FromCandidates(IReadOnlyList<PlateCandidate> sortedCandidates)
    {
        var bestScore = sortedCandidates[0].LogScore;
        var denominator = 0.0;
        foreach (var candidate in sortedCandidates) denominator += Math.Exp(candidate.LogScore - bestScore);

        return new PlateDecodeResult(DecodeStatus.Success, sortedCandidates) { FormatConfidence = 1.0 / denominator };
    }
}

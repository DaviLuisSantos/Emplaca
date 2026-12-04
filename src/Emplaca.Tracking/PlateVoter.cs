using Emplaca.Core;

namespace Emplaca.Tracking;

/// <summary>Options for <see cref="PlateVoter"/>.</summary>
public sealed record VotingOptions
{
    /// <summary>
    /// Upper bound on the total evidence weight. Consecutive frames of one vehicle are strongly correlated (same plate, same
    /// lighting, same blur), so treating N frames as N independent observations would make the fused distribution
    /// overconfident. When the weights sum to more than this, they are scaled down to it. Defaults to 3.
    /// </summary>
    public float MaxEffectiveFrames { get; init; } = 3f;

    /// <summary>
    /// Within one frame and position, no symbol is treated as more than this many times less likely than that frame's best symbol.
    /// This bounds how much a single frame can veto a symbol: one blurred frame that is confidently wrong cannot outvote several
    /// frames that agree. The bound is relative to the frame's own best symbol (not an absolute floor), so a clean single frame
    /// is left practically unchanged. Defaults to 1000.
    /// </summary>
    public float MaxLikelihoodRatio { get; init; } = 1000f;
}

/// <summary>
/// Fuses the recognizer output of several frames of the same plate and decodes the result.
/// </summary>
/// <remarks>
/// Fusion is a weighted product of experts over the per-position distributions (a weighted sum of log-probabilities,
/// renormalized) and happens <em>before</em> the syntactic decoder. Voting on decoded text would throw away the information
/// that two frames that are each unsure about a different character can still pin the plate down together.
/// </remarks>
public sealed class PlateVoter
{
    private readonly PlateDecoder _decoder;
    private readonly VotingOptions _options;
    private readonly double[][] _logs = new double[PlateFormats.Length][];
    private double _totalWeight;

    /// <summary>Creates an empty voter.</summary>
    public PlateVoter(PlateDecoder? decoder = null, VotingOptions? options = null)
    {
        _decoder = decoder ?? new PlateDecoder();
        _options = options ?? new VotingOptions();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(_options.MaxEffectiveFrames);
        ArgumentOutOfRangeException.ThrowIfLessThan(_options.MaxLikelihoodRatio, 1f);
        for (var k = 0; k < _logs.Length; k++) _logs[k] = new double[PlateAlphabet.Size];
    }

    /// <summary>Number of frames added.</summary>
    public int Frames { get; private set; }

    /// <summary>Adds one frame's per-position distributions with the given weight (e.g. the detector confidence).</summary>
    public void Add(IReadOnlyList<CharDistribution> positions, float weight = 1f)
    {
        ArgumentNullException.ThrowIfNull(positions);
        if (positions.Count != PlateFormats.Length)
        {
            throw new ArgumentException($"Expected {PlateFormats.Length} positions, got {positions.Count}.", nameof(positions));
        }
        ArgumentOutOfRangeException.ThrowIfNegative(weight);
        if (weight == 0f) return;

        var maxPenalty = Math.Log(_options.MaxLikelihoodRatio);
        for (var k = 0; k < positions.Count; k++)
        {
            var distribution = positions[k] ?? throw new ArgumentException($"Position {k} is null.", nameof(positions));
            var best = Math.Log(distribution.Best().Probability);
            for (var s = 0; s < PlateAlphabet.Size; s++)
            {
                var log = distribution[s] > 0f ? Math.Log(distribution[s]) : double.NegativeInfinity;
                _logs[k][s] += weight * Math.Max(log, best - maxPenalty);
            }
        }
        _totalWeight += weight;
        Frames++;
    }

    /// <summary>The fused distributions, or an empty list before the first frame.</summary>
    public IReadOnlyList<CharDistribution> Combined
    {
        get
        {
            if (Frames == 0) return [];

            var scale = _totalWeight > _options.MaxEffectiveFrames ? _options.MaxEffectiveFrames / _totalWeight : 1.0;
            var result = new CharDistribution[PlateFormats.Length];
            var probabilities = new float[PlateAlphabet.Size];
            for (var k = 0; k < result.Length; k++)
            {
                var max = _logs[k].Max();
                for (var s = 0; s < probabilities.Length; s++) probabilities[s] = (float)Math.Exp((_logs[k][s] - max) * scale);
                result[k] = CharDistribution.FromProbabilities(probabilities); // renormalizes
            }
            return result;
        }
    }

    /// <summary>Decodes the fused distributions; fails with <see cref="DecodeStatus.WrongLength"/> before the first frame.</summary>
    public PlateDecodeResult Decode() => Frames == 0 ? _decoder.Decode([]) : _decoder.Decode(Combined);
}

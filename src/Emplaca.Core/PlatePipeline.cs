namespace Emplaca.Core;

/// <summary>One plate found in a frame: where it is, and what it reads.</summary>
/// <param name="Detection">Detector box in frame coordinates.</param>
/// <param name="Reading">Syntactic decoding of the recognizer output for the cropped box.</param>
/// <param name="Distributions">
/// The recognizer's per-position distributions behind <paramref name="Reading"/> (empty when not available). Multi-frame
/// voting fuses these rather than the decoded text.
/// </param>
public sealed record PlateReading(PlateDetection Detection, PlateDecodeResult Reading, IReadOnlyList<CharDistribution>? Distributions = null)
{
    /// <summary>Per-position distributions the reading was decoded from; empty when the producer did not keep them.</summary>
    public IReadOnlyList<CharDistribution> Distributions { get; } = Distributions ?? [];

    /// <summary>The decoded plate, or null when the crop could not be read as a valid plate.</summary>
    public LicensePlate? Plate => Reading.Plate;
}

/// <summary>Options for <see cref="PlatePipeline"/>.</summary>
public sealed record PlatePipelineOptions
{
    /// <summary>Detections below this score are ignored. Defaults to 0.3.</summary>
    public float MinDetectionConfidence { get; init; } = 0.3f;

    /// <summary>Context kept around each box when cropping, as a fraction of the box size per side. Defaults to 0.08.</summary>
    public float CropMargin { get; init; } = 0.08f;

    /// <summary>At most this many plates are read per frame, best detections first. Defaults to 4.</summary>
    public int MaxPlates { get; init; } = 4;

    /// <summary>
    /// With a fallback detector: it only runs on frames where no reading of the first pass reaches this joint probability, i.e.
    /// where the first pass found nothing it could read. Defaults to 0.5.
    /// </summary>
    public double FallbackBelowProbability { get; init; } = 0.5;
}

/// <summary>Frame -> detector -> crop -> recognizer -> syntactic decoder, with any detector and recognizer implementation.</summary>
public sealed class PlatePipeline
{
    private readonly IPlateDetector _detector;
    private readonly IPlateDetector? _fallback;
    private readonly IPlateRecognizer _recognizer;
    private readonly PlateDecoder _decoder;
    private readonly PlatePipelineOptions _options;

    /// <summary>Creates a pipeline; <paramref name="decoder"/> and <paramref name="options"/> default to the standard ones.</summary>
    /// <param name="detector">First, cheap detector, run on every frame.</param>
    /// <param name="recognizer">Reads the crops.</param>
    /// <param name="decoder">Syntactic decoder.</param>
    /// <param name="options">Pipeline options.</param>
    /// <param name="fallback">
    /// A slower detector (for example one that looks at the frame in tiles to find small plates), run only when the first pass
    /// produced no reading with probability of at least <see cref="PlatePipelineOptions.FallbackBelowProbability"/>. Boxes it finds
    /// on top of ones already read are dropped.
    /// </param>
    public PlatePipeline(IPlateDetector detector, IPlateRecognizer recognizer, PlateDecoder? decoder = null, PlatePipelineOptions? options = null,
        IPlateDetector? fallback = null)
    {
        _fallback = fallback;
        _detector = detector ?? throw new ArgumentNullException(nameof(detector));
        _recognizer = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
        _decoder = decoder ?? new PlateDecoder();
        _options = options ?? new PlatePipelineOptions();
        ArgumentOutOfRangeException.ThrowIfLessThan(_options.MaxPlates, 1);
    }

    /// <summary>Finds and reads the plates in one frame. Results are ordered by detector confidence, best first.</summary>
    public IReadOnlyList<PlateReading> Process(GrayImage frame)
    {
        if (frame.IsEmpty) throw new ArgumentException("Frame is empty.", nameof(frame));

        var readings = Read(frame, Select(_detector.Detect(frame)));
        if (_fallback is null || readings.Any(r => (r.Reading.Best?.JointProbability ?? 0) >= _options.FallbackBelowProbability)) return readings;

        var seen = readings.Select(static r => r.Detection).ToList();
        var extra = Read(frame, Select(_fallback.Detect(frame)).Where(d => seen.All(k => k.IoU(d) <= 0.5f)));
        return [.. readings.Concat(extra).OrderByDescending(static r => r.Detection.Confidence).Take(_options.MaxPlates)];
    }

    private IEnumerable<PlateDetection> Select(IEnumerable<PlateDetection> detections) =>
        detections.Where(b => b.Confidence >= _options.MinDetectionConfidence).OrderByDescending(static b => b.Confidence).Take(_options.MaxPlates);

    private List<PlateReading> Read(GrayImage frame, IEnumerable<PlateDetection> detections)
    {
        var boxes = new List<PlateDetection>();
        var crops = new List<GrayImage>();
        foreach (var box in detections)
        {
            if (!frame.TryCrop(box, _options.CropMargin, out var crop)) continue;
            boxes.Add(box);
            crops.Add(crop);
        }
        if (boxes.Count == 0) return [];

        var distributions = _recognizer.RecognizeBatch(crops);
        var readings = new List<PlateReading>(boxes.Count);
        for (var i = 0; i < boxes.Count; i++) readings.Add(new PlateReading(boxes[i], _decoder.Decode(distributions[i]), distributions[i]));
        return readings;
    }
}

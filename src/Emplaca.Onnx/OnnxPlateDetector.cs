using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Emplaca.Core;

namespace Emplaca.Onnx;

/// <summary>
/// Runs a Emplaca detector model (see training/placa_train/detector_export.py):
/// input <c>image</c> float32 [1, 1, 320, 512] in [0, 1] (the frame letterboxed: aspect ratio kept, padded with gray);
/// outputs <c>scores</c> float32 [1, 1, 80, 128] (non-zero only at local maxima) and <c>boxes</c> float32 [1, 4, 80, 128]
/// (x1, y1, x2, y2 in model-input pixels). Boxes are mapped back to the coordinates of the frame passed to
/// <see cref="Detect"/>. Thread-safe: one instance can serve concurrent callers.
/// </summary>
public sealed class OnnxPlateDetector : IPlateDetector, IDisposable
{
    /// <summary>Model input height in pixels.</summary>
    public const int InputHeight = 320;

    /// <summary>Model input width in pixels.</summary>
    public const int InputWidth = 512;

    /// <summary>Padding value (0-255) around the letterboxed frame.</summary>
    public const byte PadValue = 114;

    /// <summary>Overlapping detections above this IoU are merged into the best-scoring one.</summary>
    public const float NmsIoU = 0.5f;

    private const int GridHeight = InputHeight / 4;
    private const int GridWidth = InputWidth / 4;
    private const string InputName = "image";

    private readonly InferenceSession _session;
    private readonly float _minScore;
    private readonly int _maxDetections;

    /// <summary>Loads a model from disk. Pass <paramref name="options"/> to select an execution provider (e.g. DirectML).</summary>
    /// <param name="modelPath">Path of the detector ONNX file.</param>
    /// <param name="options">Optional session options.</param>
    /// <param name="minScore">Peaks below this objectness are not reported. The pipeline applies its own, usually higher, threshold.</param>
    /// <param name="maxDetections">Upper bound of boxes returned per frame.</param>
    public OnnxPlateDetector(string modelPath, SessionOptions? options = null, float minScore = 0.1f, int maxDetections = 16)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        (_minScore, _maxDetections) = Validate(minScore, maxDetections);
    }

    /// <summary>Loads a model from memory.</summary>
    public OnnxPlateDetector(byte[] model, SessionOptions? options = null, float minScore = 0.1f, int maxDetections = 16)
    {
        ArgumentNullException.ThrowIfNull(model);
        _session = options is null ? new InferenceSession(model) : new InferenceSession(model, options);
        (_minScore, _maxDetections) = Validate(minScore, maxDetections);
    }

    /// <inheritdoc />
    public IReadOnlyList<PlateDetection> Detect(GrayImage frame)
    {
        if (frame.IsEmpty) throw new ArgumentException("Frame is empty.", nameof(frame));

        var input = new DenseTensor<float>([1, 1, InputHeight, InputWidth]);
        var letterbox = Letterbox(frame, input.Buffer.Span);

        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(InputName, input)], ["scores", "boxes"]);
        var scores = results[0].AsTensor<float>();
        var boxes = results[1].AsTensor<float>();

        var found = new List<PlateDetection>();
        for (var y = 0; y < GridHeight; y++)
        {
            for (var x = 0; x < GridWidth; x++)
            {
                var score = scores[0, 0, y, x];
                if (score < _minScore) continue;
                var box = letterbox.ToFrame(boxes[0, 0, y, x], boxes[0, 1, y, x], boxes[0, 2, y, x], boxes[0, 3, y, x], score, frame);
                if (box is { } b) found.Add(b);
            }
        }
        return NonMaxSuppression(found, _maxDetections);
    }

    /// <summary>Best-first greedy suppression of boxes that overlap an already kept one by more than <see cref="NmsIoU"/>.</summary>
    internal static List<PlateDetection> NonMaxSuppression(List<PlateDetection> candidates, int limit)
    {
        // Stable sort so equal scores keep scan order, like numpy's stable argsort in the Python reference.
        var ordered = candidates.Select((d, i) => (d, i)).OrderByDescending(t => t.d.Confidence).ThenBy(t => t.i).Select(t => t.d);
        var kept = new List<PlateDetection>();
        foreach (var candidate in ordered)
        {
            if (kept.Any(k => k.IoU(candidate) > NmsIoU)) continue;
            kept.Add(candidate);
            if (kept.Count == limit) break;
        }
        return kept;
    }

    /// <summary>Frame -> model input floats in [0, 1]: scaled to fit 512x320 keeping the aspect ratio, centered on a gray canvas.</summary>
    internal static LetterboxInfo Letterbox(GrayImage frame, Span<float> destination)
    {
        var scale = Math.Min((float)InputWidth / frame.Width, (float)InputHeight / frame.Height);
        var width = Math.Clamp((int)MathF.Round(frame.Width * scale), 1, InputWidth);
        var height = Math.Clamp((int)MathF.Round(frame.Height * scale), 1, InputHeight);
        var padX = (InputWidth - width) / 2;
        var padY = (InputHeight - height) / 2;

        if (width == InputWidth && height == InputHeight && frame.Width == InputWidth && frame.Height == InputHeight)
        {
            for (var i = 0; i < destination.Length; i++) destination[i] = frame.Pixels[i] / 255f;
            return new LetterboxInfo(1f, 0, 0);
        }

        destination.Fill(PadValue);
        var resized = new float[width * height];
        GrayResizer.Resize(frame.Pixels, frame.Width, frame.Height, resized, width, height);
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++) destination[(padY + y) * InputWidth + padX + x] = resized[y * width + x];
        }
        for (var i = 0; i < destination.Length; i++) destination[i] /= 255f;
        return new LetterboxInfo(scale, padX, padY);
    }

    /// <summary>How a frame was placed inside the model input; maps model-input boxes back to frame pixels.</summary>
    internal readonly record struct LetterboxInfo(float Scale, int PadX, int PadY)
    {
        public PlateDetection? ToFrame(float x1, float y1, float x2, float y2, float score, GrayImage frame)
        {
            var left = Math.Clamp((x1 - PadX) / Scale, 0, frame.Width);
            var top = Math.Clamp((y1 - PadY) / Scale, 0, frame.Height);
            var right = Math.Clamp((x2 - PadX) / Scale, 0, frame.Width);
            var bottom = Math.Clamp((y2 - PadY) / Scale, 0, frame.Height);
            return right - left < 1 || bottom - top < 1 ? null : new PlateDetection(left, top, right - left, bottom - top, score);
        }
    }

    private (float MinScore, int MaxDetections) Validate(float minScore, int maxDetections)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxDetections, 1);
        var ok = _session.InputMetadata.TryGetValue(InputName, out var input)
                 && _session.OutputMetadata.ContainsKey("scores") && _session.OutputMetadata.ContainsKey("boxes");
        if (!ok)
        {
            _session.Dispose();
            throw new InvalidOperationException(
                $"Not a Emplaca detector: expected input '{InputName}' and outputs 'scores' and 'boxes'.");
        }

        var dims = input!.Dimensions;
        if (dims.Length != 4 || dims[2] != InputHeight || dims[3] != InputWidth)
        {
            _session.Dispose();
            throw new InvalidOperationException(
                $"Unsupported model input shape [{string.Join(", ", dims)}]; expected [N, 1, {InputHeight}, {InputWidth}].");
        }
        return (minScore, maxDetections);
    }

    /// <inheritdoc />
    public void Dispose() => _session.Dispose();
}

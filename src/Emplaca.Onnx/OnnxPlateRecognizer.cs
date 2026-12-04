using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Emplaca.Core;

namespace Emplaca.Onnx;

/// <summary>
/// Runs a Emplaca recognizer model (see training/placa_train/export.py):
/// input <c>image</c> float32 [N, 1, 64, 192] in [0, 1]; output <c>probs</c> float32 [N, 7, 36] (softmax per position,
/// symbols in <see cref="PlateAlphabet.Symbols"/> order). Thread-safe: one instance can serve concurrent callers.
/// </summary>
public sealed class OnnxPlateRecognizer : IPlateRecognizer, IDisposable
{
    /// <summary>Model input height in pixels.</summary>
    public const int InputHeight = 64;

    /// <summary>Model input width in pixels.</summary>
    public const int InputWidth = 192;

    private const string InputName = "image";
    private const string OutputName = "probs";

    private readonly InferenceSession _session;

    /// <summary>Loads a model from disk. Pass <paramref name="options"/> to select an execution provider (e.g. DirectML).</summary>
    public OnnxPlateRecognizer(string modelPath, SessionOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        ValidateModel();
    }

    /// <summary>Loads a model from memory.</summary>
    public OnnxPlateRecognizer(byte[] model, SessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        _session = options is null ? new InferenceSession(model) : new InferenceSession(model, options);
        ValidateModel();
    }

    /// <inheritdoc />
    public IReadOnlyList<CharDistribution> Recognize(GrayImage plate) => RecognizeBatch([plate])[0];

    /// <inheritdoc />
    public IReadOnlyList<IReadOnlyList<CharDistribution>> RecognizeBatch(IReadOnlyList<GrayImage> plates)
    {
        ArgumentNullException.ThrowIfNull(plates);
        if (plates.Count == 0) return [];

        const int planeSize = InputHeight * InputWidth;
        var input = new DenseTensor<float>([plates.Count, 1, InputHeight, InputWidth]);
        for (var n = 0; n < plates.Count; n++)
        {
            Preprocess(plates[n], input.Buffer.Span.Slice(n * planeSize, planeSize));
        }

        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(InputName, input)], [OutputName]);
        var probs = results[0].AsTensor<float>();

        var output = new IReadOnlyList<CharDistribution>[plates.Count];
        for (var n = 0; n < plates.Count; n++)
        {
            var positions = new CharDistribution[PlateFormats.Length];
            for (var p = 0; p < positions.Length; p++)
            {
                var slice = new float[PlateAlphabet.Size];
                for (var s = 0; s < slice.Length; s++) slice[s] = probs[n, p, s];
                positions[p] = CharDistribution.FromProbabilities(slice);
            }
            output[n] = positions;
        }
        return output;
    }

    /// <summary>Grayscale bytes -> model input floats in [0, 1], resizing when the image is not 192x64.</summary>
    internal static void Preprocess(GrayImage image, Span<float> destination)
    {
        if (image.IsEmpty) throw new ArgumentException("Image is empty.", nameof(image));

        if (image.Width == InputWidth && image.Height == InputHeight)
        {
            for (var i = 0; i < destination.Length; i++) destination[i] = image.Pixels[i] / 255f;
            return;
        }

        GrayResizer.Resize(image.Pixels, image.Width, image.Height, destination, InputWidth, InputHeight);
        for (var i = 0; i < destination.Length; i++) destination[i] /= 255f;
    }

    private void ValidateModel()
    {
        if (!_session.InputMetadata.TryGetValue(InputName, out var input) || !_session.OutputMetadata.ContainsKey(OutputName))
        {
            _session.Dispose();
            throw new InvalidOperationException(
                $"Not a Emplaca recognizer: expected input '{InputName}' and output '{OutputName}'.");
        }

        var dims = input.Dimensions;
        if (dims.Length != 4 || dims[2] != InputHeight || dims[3] != InputWidth)
        {
            _session.Dispose();
            throw new InvalidOperationException(
                $"Unsupported model input shape [{string.Join(", ", dims)}]; expected [N, 1, {InputHeight}, {InputWidth}].");
        }
    }

    /// <inheritdoc />
    public void Dispose() => _session.Dispose();
}

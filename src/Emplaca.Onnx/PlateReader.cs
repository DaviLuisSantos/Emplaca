using Emplaca.Core;

namespace Emplaca.Onnx;

/// <summary>Convenience pipeline: recognizer output -> syntactic decoder -> plate.</summary>
public sealed class PlateReader
{
    private readonly IPlateRecognizer _recognizer;
    private readonly PlateDecoder _decoder;

    /// <summary>Creates a reader around any recognizer.</summary>
    public PlateReader(IPlateRecognizer recognizer, PlateDecoder? decoder = null)
    {
        _recognizer = recognizer ?? throw new ArgumentNullException(nameof(recognizer));
        _decoder = decoder ?? new PlateDecoder();
    }

    /// <summary>Reads one cropped plate image.</summary>
    public PlateDecodeResult Read(GrayImage plate) => _decoder.Decode(_recognizer.Recognize(plate));

    /// <summary>Reads several cropped plate images in one inference call.</summary>
    public IReadOnlyList<PlateDecodeResult> ReadBatch(IReadOnlyList<GrayImage> plates) =>
        [.. _recognizer.RecognizeBatch(plates).Select(_decoder.Decode)];
}

namespace Emplaca.Core;

/// <summary>
/// A character recognizer for a cropped license plate image. Implementations return one
/// <see cref="CharDistribution"/> per plate position (<see cref="PlateFormats.Length"/> of them) and leave
/// format validation to <see cref="PlateDecoder"/>.
/// </summary>
public interface IPlateRecognizer
{
    /// <summary>Recognizes a single cropped plate image.</summary>
    IReadOnlyList<CharDistribution> Recognize(GrayImage plate);

    /// <summary>Recognizes several cropped plate images; implementations may batch for throughput.</summary>
    IReadOnlyList<IReadOnlyList<CharDistribution>> RecognizeBatch(IReadOnlyList<GrayImage> plates);
}

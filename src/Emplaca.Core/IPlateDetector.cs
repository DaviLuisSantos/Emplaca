namespace Emplaca.Core;

/// <summary>Locates license plates in a full frame. Implementations return boxes best first, in frame pixel coordinates.</summary>
public interface IPlateDetector
{
    /// <summary>Detects plates in <paramref name="frame"/>; an empty list means none was found.</summary>
    IReadOnlyList<PlateDetection> Detect(GrayImage frame);
}

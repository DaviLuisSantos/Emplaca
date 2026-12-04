namespace Emplaca.Core;

/// <summary>An axis-aligned plate box in the pixel coordinates of the frame it was detected in.</summary>
/// <param name="X">Left edge.</param>
/// <param name="Y">Top edge.</param>
/// <param name="Width">Box width.</param>
/// <param name="Height">Box height.</param>
/// <param name="Confidence">Detector score in [0, 1].</param>
public readonly record struct PlateDetection(float X, float Y, float Width, float Height, float Confidence)
{
    /// <summary>Right edge.</summary>
    public float Right => X + Width;

    /// <summary>Bottom edge.</summary>
    public float Bottom => Y + Height;

    /// <summary>Intersection over union with another box; 0 when they do not overlap.</summary>
    public float IoU(PlateDetection other)
    {
        var w = Math.Min(Right, other.Right) - Math.Max(X, other.X);
        var h = Math.Min(Bottom, other.Bottom) - Math.Max(Y, other.Y);
        if (w <= 0 || h <= 0) return 0;

        var intersection = w * h;
        return intersection / (Width * Height + other.Width * other.Height - intersection);
    }
}

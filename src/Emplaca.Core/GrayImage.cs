namespace Emplaca.Core;

/// <summary>
/// An 8-bit grayscale image, row-major, tightly packed (stride == width).
/// This is the only image type the recognition contracts depend on, so the Core stays free of imaging libraries.
/// </summary>
public readonly record struct GrayImage
{
    /// <summary>Creates an image; <paramref name="pixels"/> must hold exactly <c>width * height</c> bytes.</summary>
    public GrayImage(byte[] pixels, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(pixels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (pixels.Length != checked(width * height))
        {
            throw new ArgumentException($"Expected {width * height} bytes for {width}x{height}, got {pixels.Length}.", nameof(pixels));
        }

        Pixels = pixels;
        Width = width;
        Height = height;
    }

    /// <summary>Pixel data, row-major.</summary>
    public byte[] Pixels { get; }

    /// <summary>Width in pixels.</summary>
    public int Width { get; }

    /// <summary>Height in pixels.</summary>
    public int Height { get; }

    /// <summary>True for a <c>default</c> instance (no pixel data).</summary>
    public bool IsEmpty => Pixels is null;
}

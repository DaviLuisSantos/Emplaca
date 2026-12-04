using Emplaca.Core;

namespace Emplaca.Cli;

/// <summary>
/// Blanks the top rows of frames, per frame width. Some cameras burn text into the frame (date, time, even the plate the camera's
/// own software read); a detector or reader that sees it can be handed the answer. This hides it for benchmarks on such captures.
/// </summary>
internal sealed class FrameMask
{
    private readonly Dictionary<int, int> _rowsByWidth;

    public FrameMask(int width, int rows) : this(new Dictionary<int, int> { [width] = rows }) { }

    private FrameMask(Dictionary<int, int> rowsByWidth) => _rowsByWidth = rowsByWidth;

    /// <summary>
    /// Parses <c>"1280:48"</c> (frames 1280 pixels wide lose their top 48 rows) or a comma-separated list such as
    /// <c>"1280:48,1920:64"</c> for installations that mix resolutions. Returns null for null input.
    /// </summary>
    public static FrameMask? Parse(string? text)
    {
        if (text is null) return null;
        var rowsByWidth = new Dictionary<int, int>();
        foreach (var item in text.Split(','))
        {
            var parts = item.Trim().Split(':');
            if (parts.Length != 2 || !int.TryParse(parts[0], out var width) || !int.TryParse(parts[1], out var rows) || width <= 0 || rows <= 0
                || !rowsByWidth.TryAdd(width, rows))
            {
                throw new UsageException($"--mask-header expects WIDTH:ROWS[,WIDTH:ROWS...] with each width once (for example 1280:48,1920:64), got '{text}'.");
            }
        }
        return new FrameMask(rowsByWidth);
    }

    /// <summary>The frame with its top rows set to black when its width has a mask; otherwise the frame itself.</summary>
    public GrayImage Apply(GrayImage frame)
    {
        if (frame.IsEmpty || !_rowsByWidth.TryGetValue(frame.Width, out var rows)) return frame;

        var pixels = (byte[])frame.Pixels.Clone();
        Array.Clear(pixels, 0, Math.Min(rows, frame.Height) * frame.Width);
        return new GrayImage(pixels, frame.Width, frame.Height);
    }
}

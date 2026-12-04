namespace Emplaca.Onnx;

/// <summary>
/// Separable grayscale resampling: area averaging along an axis that shrinks, linear interpolation along
/// one that grows. This follows the training pipeline's policy (OpenCV INTER_AREA when shrinking, a smooth
/// interpolator otherwise); callers who need bit-exact parity with OpenCV can resize beforehand and pass an
/// image that already has the model's input size.
/// </summary>
internal static class GrayResizer
{
    /// <summary>Resizes <paramref name="source"/> into <paramref name="destination"/> as floats in [0, 255].</summary>
    public static void Resize(ReadOnlySpan<byte> source, int srcWidth, int srcHeight, Span<float> destination, int dstWidth, int dstHeight)
    {
        var horizontal = BuildTaps(srcWidth, dstWidth);
        var vertical = BuildTaps(srcHeight, dstHeight);

        // Horizontal pass: srcHeight rows x dstWidth columns.
        var temp = new float[srcHeight * dstWidth];
        for (var y = 0; y < srcHeight; y++)
        {
            var row = source.Slice(y * srcWidth, srcWidth);
            for (var x = 0; x < dstWidth; x++)
            {
                var (start, weights) = horizontal[x];
                var sum = 0f;
                for (var k = 0; k < weights.Length; k++) sum += row[start + k] * weights[k];
                temp[y * dstWidth + x] = sum;
            }
        }

        // Vertical pass.
        for (var y = 0; y < dstHeight; y++)
        {
            var (start, weights) = vertical[y];
            for (var x = 0; x < dstWidth; x++)
            {
                var sum = 0f;
                for (var k = 0; k < weights.Length; k++) sum += temp[(start + k) * dstWidth + x] * weights[k];
                destination[y * dstWidth + x] = sum;
            }
        }
    }

    private static (int Start, float[] Weights)[] BuildTaps(int srcSize, int dstSize)
    {
        var taps = new (int, float[])[dstSize];
        var scale = (double)srcSize / dstSize;

        for (var i = 0; i < dstSize; i++)
        {
            if (scale > 1.0)
            {
                // Area: weight each source pixel by its overlap with [i*scale, (i+1)*scale).
                var from = i * scale;
                var to = Math.Min((i + 1) * scale, srcSize);
                var first = (int)Math.Floor(from);
                var last = Math.Min((int)Math.Ceiling(to) - 1, srcSize - 1);
                var weights = new float[last - first + 1];
                for (var s = first; s <= last; s++)
                {
                    weights[s - first] = (float)((Math.Min(s + 1, to) - Math.Max(s, from)) / (to - from));
                }
                taps[i] = (first, weights);
            }
            else
            {
                // Linear with half-pixel centers.
                var center = (i + 0.5) * scale - 0.5;
                var lo = (int)Math.Floor(center);
                var frac = (float)(center - lo);
                var a = Math.Clamp(lo, 0, srcSize - 1);
                var b = Math.Clamp(lo + 1, 0, srcSize - 1);
                taps[i] = a == b ? (a, [1f]) : (a, [1f - frac, frac]);
            }
        }
        return taps;
    }
}

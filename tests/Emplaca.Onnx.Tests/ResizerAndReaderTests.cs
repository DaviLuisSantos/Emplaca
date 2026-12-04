using Emplaca.Core;
using Emplaca.Onnx;

namespace Emplaca.Onnx.Tests;

public class ResizerAndReaderTests
{
    private static float[] Resize(byte[] pixels, int w, int h, int dw, int dh)
    {
        var dst = new float[dw * dh];
        GrayResizer.Resize(pixels, w, h, dst, dw, dh);
        return dst;
    }

    [Theory]
    [InlineData(400, 130)]
    [InlineData(192, 64)]
    [InlineData(50, 20)]
    [InlineData(193, 65)]
    public void Constant_image_stays_constant(int w, int h)
    {
        var dst = Resize(Enumerable.Repeat((byte)137, w * h).ToArray(), w, h, 192, 64);

        Assert.All(dst, v => Assert.Equal(137f, v, precision: 2));
    }

    [Fact]
    public void Exact_2x_downscale_is_the_block_average()
    {
        byte[] src = [0, 100, 50, 150, 200, 20, 40, 60]; // 4x2
        var dst = Resize(src, 4, 2, 2, 1);

        Assert.Equal((0 + 100 + 200 + 20) / 4f, dst[0], precision: 3);
        Assert.Equal((50 + 150 + 40 + 60) / 4f, dst[1], precision: 3);
    }

    [Fact]
    public void Fractional_downscale_weights_sum_to_one()
    {
        // 5 -> 2 pixels: each output covers 2.5 source pixels, with partial weight on the middle one.
        byte[] src = [10, 10, 100, 200, 200];
        var dst = Resize(src, 5, 1, 2, 1);

        Assert.Equal((10 + 10 + 0.5f * 100) / 2.5f, dst[0], precision: 3);
        Assert.Equal((0.5f * 100 + 200 + 200) / 2.5f, dst[1], precision: 3);
    }

    [Fact]
    public void Upscale_interpolates_between_neighbors()
    {
        byte[] src = [0, 100];
        var dst = Resize(src, 2, 1, 4, 1);

        Assert.Equal(0f, dst[0], precision: 3);   // clamped at the border
        Assert.Equal(25f, dst[1], precision: 3);
        Assert.Equal(75f, dst[2], precision: 3);
        Assert.Equal(100f, dst[3], precision: 3);
    }

    [Fact]
    public void Preprocess_scales_exact_size_images_without_resampling()
    {
        var pixels = new byte[OnnxPlateRecognizer.InputWidth * OnnxPlateRecognizer.InputHeight];
        pixels[0] = 255;
        pixels[1] = 51;
        var dst = new float[pixels.Length];

        OnnxPlateRecognizer.Preprocess(new GrayImage(pixels, OnnxPlateRecognizer.InputWidth, OnnxPlateRecognizer.InputHeight), dst);

        Assert.Equal(1f, dst[0]);
        Assert.Equal(0.2f, dst[1], precision: 6);
        Assert.Equal(0f, dst[2]);
    }

    [Fact]
    public void Preprocess_rejects_empty_image()
    {
        Assert.Throws<ArgumentException>(() => OnnxPlateRecognizer.Preprocess(default, new float[10]));
    }

    private sealed class FakeRecognizer(string text) : IPlateRecognizer
    {
        public int Calls { get; private set; }

        public IReadOnlyList<CharDistribution> Recognize(GrayImage plate)
        {
            Calls++;
            return [.. text.Select(c => CharDistribution.FromObserved(c, ConfusionTable.Default))];
        }

        public IReadOnlyList<IReadOnlyList<CharDistribution>> RecognizeBatch(IReadOnlyList<GrayImage> plates) =>
            [.. plates.Select(Recognize)];
    }

    [Fact]
    public void Reader_decodes_recognizer_output_and_applies_format_rules()
    {
        // The "recognizer" reads a zero where a letter must be; the decoder must fix it.
        var reader = new PlateReader(new FakeRecognizer("0BC1D23"));

        var result = reader.Read(new GrayImage([0], 1, 1));

        Assert.Equal("OBC1D23", result.Plate!.Value.Value);
        Assert.Equal(PlateFormat.Mercosul, result.Plate.Value.Format);
    }

    [Fact]
    public void Reader_batch_returns_one_result_per_image()
    {
        var recognizer = new FakeRecognizer("ABC1234");
        var reader = new PlateReader(recognizer);
        var image = new GrayImage([0], 1, 1);

        var results = reader.ReadBatch([image, image, image]);

        Assert.Equal(3, results.Count);
        Assert.Equal(3, recognizer.Calls);
        Assert.All(results, r => Assert.Equal("ABC1234", r.Plate!.Value.Value));
    }

    [Fact]
    public void Reader_requires_a_recognizer()
    {
        Assert.Throws<ArgumentNullException>(() => new PlateReader(null!));
    }
}

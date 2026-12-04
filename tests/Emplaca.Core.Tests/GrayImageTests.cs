using Emplaca.Core;

namespace Emplaca.Core.Tests;

public class GrayImageTests
{
    [Fact]
    public void Valid_image_exposes_its_data()
    {
        var image = new GrayImage(new byte[6], 3, 2);

        Assert.Equal(3, image.Width);
        Assert.Equal(2, image.Height);
        Assert.False(image.IsEmpty);
    }

    [Fact]
    public void Default_image_is_empty()
    {
        Assert.True(default(GrayImage).IsEmpty);
    }

    [Theory]
    [InlineData(5, 3, 2)]
    [InlineData(7, 3, 2)]
    public void Wrong_pixel_count_is_rejected(int length, int width, int height)
    {
        Assert.Throws<ArgumentException>(() => new GrayImage(new byte[length], width, height));
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 0)]
    [InlineData(-1, 1)]
    public void Non_positive_size_is_rejected(int width, int height)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new GrayImage(new byte[1], width, height));
    }

    [Fact]
    public void Null_pixels_are_rejected()
    {
        Assert.Throws<ArgumentNullException>(() => new GrayImage(null!, 1, 1));
    }
}

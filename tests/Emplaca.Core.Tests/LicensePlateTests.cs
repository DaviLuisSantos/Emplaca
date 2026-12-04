using Emplaca.Core;

namespace Emplaca.Core.Tests;

public class LicensePlateTests
{
    [Theory]
    [InlineData("ABC1234", PlateFormat.Legacy)]
    [InlineData("ABC1D23", PlateFormat.Mercosul)]
    [InlineData("abc-1234", PlateFormat.Legacy)]
    [InlineData(" abc 1d23 ", PlateFormat.Mercosul)]
    [InlineData("ZZZ9999", PlateFormat.Legacy)]
    [InlineData("AAA0A00", PlateFormat.Mercosul)]
    public void TryParse_accepts_valid_plates(string text, PlateFormat expected)
    {
        Assert.True(LicensePlate.TryParse(text, out var plate));
        Assert.Equal(expected, plate.Format);
        Assert.Equal(7, plate.Value.Length);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("ABC123")]      // too short
    [InlineData("ABC12345")]    // too long
    [InlineData("AB1C234")]     // digit in letter slot (pos 2)
    [InlineData("1BC1234")]     // digit in letter slot (pos 0)
    [InlineData("ABCD234")]     // letter in digit slot (pos 3)
    [InlineData("ABC1DE3")]     // letter in digit slot (pos 5)
    [InlineData("ABC1D2E")]     // letter in digit slot (pos 6)
    [InlineData("ABÇ1234")]     // non-ASCII letter is stripped -> too short
    public void TryParse_rejects_invalid_text(string? text)
    {
        Assert.False(LicensePlate.TryParse(text, out _));
    }

    [Fact]
    public void Parse_throws_on_invalid_text()
    {
        Assert.Throws<FormatException>(() => LicensePlate.Parse("XYZ"));
    }

    [Theory]
    [InlineData("ABC1034", "ABC1A34")]
    [InlineData("ABC1134", "ABC1B34")]
    [InlineData("ABC1234", "ABC1C34")]
    [InlineData("ABC1534", "ABC1F34")]
    [InlineData("ABC1934", "ABC1J34")]
    public void ToMercosul_maps_fifth_digit_to_letter_A_to_J(string legacy, string expected)
    {
        var converted = LicensePlate.Parse(legacy).ToMercosul();

        Assert.Equal(expected, converted.Value);
        Assert.Equal(PlateFormat.Mercosul, converted.Format);
    }

    [Fact]
    public void ToMercosul_keeps_mercosul_plates_unchanged()
    {
        var plate = LicensePlate.Parse("ABC1D23");
        Assert.Equal(plate, plate.ToMercosul());
    }

    [Theory]
    [InlineData("ABC1234", "ABC1C34", true)]
    [InlineData("ABC1234", "ABC-1234", true)]
    [InlineData("ABC1C34", "ABC1C34", true)]
    [InlineData("ABC1234", "ABC1D34", false)]
    [InlineData("ABC1234", "ABC1235", false)]
    public void IsEquivalentTo_accounts_for_mercosul_conversion(string a, string b, bool expected)
    {
        Assert.Equal(expected, LicensePlate.Parse(a).IsEquivalentTo(LicensePlate.Parse(b)));
    }

    [Theory]
    [InlineData("abc1234", "ABC-1234")]
    [InlineData("abc1d23", "ABC1D23")]
    public void ToDisplayString_formats_by_layout(string text, string expected)
    {
        Assert.Equal(expected, LicensePlate.Parse(text).ToDisplayString());
    }

    [Fact]
    public void Default_plate_is_safe_to_use()
    {
        LicensePlate plate = default;
        Assert.Equal(string.Empty, plate.ToString());
        Assert.False(plate.IsEquivalentTo(LicensePlate.Parse("ABC1234")));
    }
}

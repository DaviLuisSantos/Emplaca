using Emplaca.Core;

namespace Emplaca.Core.Tests;

/// <summary>Decoding plain text (OCR engines without probabilities).</summary>
public class PlateDecoderTextTests
{
    private readonly PlateDecoder _decoder = new();

    [Theory]
    [InlineData("ABC1234", "ABC1234", PlateFormat.Legacy)]
    [InlineData("ABC1D23", "ABC1D23", PlateFormat.Mercosul)]
    [InlineData("abc-1234", "ABC1234", PlateFormat.Legacy)]
    public void Exact_reads_are_kept(string raw, string expected, PlateFormat format)
    {
        var result = _decoder.Decode(raw);

        Assert.True(result.IsSuccess);
        Assert.Equal(expected, result.Plate!.Value.Value);
        Assert.Equal(format, result.Plate.Value.Format);
        Assert.Empty(result.Best!.CorrectedPositions);
    }

    // Letter slots (0-2, and 4 for Mercosul) receiving digits.
    [Theory]
    [InlineData("0BC1234", "OBC1234", 0)]   // 0 -> O
    [InlineData("A8C1234", "ABC1234", 1)]   // 8 -> B
    [InlineData("AB51234", "ABS1234", 2)]   // 5 -> S
    [InlineData("1BC1234", "IBC1234", 0)]   // 1 -> I
    [InlineData("A2C1234", "AZC1234", 1)]   // 2 -> Z
    [InlineData("AB61234", "ABG1234", 2)]   // 6 -> G
    [InlineData("4BC1234", "ABC1234", 0)]   // 4 -> A
    public void Digits_in_letter_slots_are_corrected(string raw, string expected, int position)
    {
        var result = _decoder.Decode(raw);

        Assert.Equal(expected, result.Plate!.Value.Value);
        Assert.Contains(position, result.Best!.CorrectedPositions);
    }

    // Digit slots (3, 5, 6 always; 4 for legacy) receiving letters.
    [Theory]
    [InlineData("ABCO234", "ABC0234", 3)]   // O -> 0
    [InlineData("ABCI234", "ABC1234", 3)]   // I -> 1
    [InlineData("ABC12B4", "ABC1284", 5)]   // B -> 8
    [InlineData("ABC123S", "ABC1235", 6)]   // S -> 5
    [InlineData("ABC1D2Z", "ABC1D22", 6)]   // Z -> 2 (Mercosul)
    [InlineData("ABC1DG3", "ABC1D63", 5)]   // G -> 6 (Mercosul)
    [InlineData("ABC1DQ3", "ABC1D03", 5)]   // Q -> 0 (Mercosul)
    public void Letters_in_digit_slots_are_corrected(string raw, string expected, int position)
    {
        var result = _decoder.Decode(raw);

        Assert.Equal(expected, result.Plate!.Value.Value);
        Assert.Contains(position, result.Best!.CorrectedPositions);
    }

    [Fact]
    public void Legacy_wins_when_fifth_char_is_an_unambiguous_digit()
    {
        var result = _decoder.Decode("ABC1734");

        Assert.Equal(PlateFormat.Legacy, result.Plate!.Value.Format);
        Assert.True(result.FormatConfidence > 0.9);
    }

    [Fact]
    public void Mercosul_wins_when_fifth_char_is_an_unambiguous_letter()
    {
        var result = _decoder.Decode("ABC1K34");

        Assert.Equal(PlateFormat.Mercosul, result.Plate!.Value.Format);
        Assert.Single(result.Candidates); // K has no digit look-alike, legacy is rejected outright
        Assert.Equal(1.0, result.FormatConfidence, precision: 6);
    }

    [Fact]
    public void Ambiguous_fifth_char_keeps_both_formats_ranked()
    {
        // '8' read at position 4: legacy ABC1834 (exact) vs Mercosul ABC1B34 (B<->8 confusion).
        var result = _decoder.Decode("ABC1834");

        Assert.Equal(2, result.Candidates.Count);
        Assert.Equal("ABC1834", result.Candidates[0].Plate.Value);
        Assert.Equal("ABC1B34", result.Candidates[1].Plate.Value);
        Assert.True(result.FormatConfidence is > 0.5 and < 1.0);
    }

    [Theory]
    [InlineData("ABC123")]
    [InlineData("ABC12345")]
    [InlineData("")]
    [InlineData("---")]
    public void Wrong_length_fails(string raw)
    {
        var result = _decoder.Decode(raw);

        Assert.False(result.IsSuccess);
        Assert.Equal(DecodeStatus.WrongLength, result.Status);
        Assert.Null(result.Plate);
        Assert.Empty(result.Candidates);
    }

    [Fact]
    public void Character_without_look_alike_in_digit_slot_fails()
    {
        var result = _decoder.Decode("ABC1KK4"); // K at position 5 has no digit look-alike

        Assert.False(result.IsSuccess);
        Assert.Equal(DecodeStatus.NoValidFormat, result.Status);
    }

    [Fact]
    public void Low_weight_confusion_still_resolves()
    {
        var result = _decoder.Decode("A3C1234"); // 3 -> E has a small weight but is the only letter option

        Assert.Equal("AEC1234", result.Plate!.Value.Value);
        Assert.Equal(0.03f, result.Best!.CharConfidences[1], precision: 6);
    }

    [Fact]
    public void Empty_confusion_table_makes_decoding_strict()
    {
        var strict = new PlateDecoder(new PlateDecoderOptions { Confusions = ConfusionTable.Empty });

        Assert.Equal(DecodeStatus.NoValidFormat, strict.Decode("0BC1234").Status);
        Assert.True(strict.Decode("ABC1234").IsSuccess);
    }

    [Fact]
    public void Restricting_formats_forces_mercosul()
    {
        var mercosulOnly = new PlateDecoder(new PlateDecoderOptions { Formats = [PlateFormat.Mercosul] });

        var result = mercosulOnly.Decode("ABC1834");

        Assert.Equal("ABC1B34", result.Plate!.Value.Value);
        Assert.Contains(4, result.Best!.CorrectedPositions);
    }

    [Fact]
    public void No_formats_is_rejected()
    {
        Assert.Throws<ArgumentException>(() => new PlateDecoder(new PlateDecoderOptions { Formats = [] }));
    }

    [Fact]
    public void Readme_example_holds()
    {
        var result = _decoder.Decode("A8C-1Z34");

        Assert.Equal("ABC1Z34", result.Plate!.Value.Value);
        Assert.Equal("ABC1234", result.Candidates[1].Plate.Value);
        Assert.Equal(0.9, result.FormatConfidence, precision: 3);
        Assert.Equal(new[] { 1 }, result.Best!.CorrectedPositions);
    }
}

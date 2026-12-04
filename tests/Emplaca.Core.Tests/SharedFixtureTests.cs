using System.Text.Json;
using Emplaca.Core;

namespace Emplaca.Core.Tests;

/// <summary>
/// Runs tests/fixtures/plate-format-cases.json, shared with the Python generator's test suite,
/// so the format rules in both languages cannot drift apart.
/// </summary>
public class SharedFixtureTests
{
    private static readonly JsonElement Cases = LoadCases();

    private static JsonElement LoadCases()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "fixtures", "plate-format-cases.json");
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }

    public static TheoryData<string, string> ValidCases()
    {
        var data = new TheoryData<string, string>();
        foreach (var c in Cases.GetProperty("valid").EnumerateArray())
        {
            data.Add(c.GetProperty("text").GetString()!, c.GetProperty("format").GetString()!);
        }
        return data;
    }

    public static TheoryData<string> InvalidCases()
    {
        var data = new TheoryData<string>();
        foreach (var c in Cases.GetProperty("invalid").EnumerateArray()) data.Add(c.GetString()!);
        return data;
    }

    public static TheoryData<string, string> ToMercosulCases()
    {
        var data = new TheoryData<string, string>();
        foreach (var c in Cases.GetProperty("toMercosul").EnumerateArray())
        {
            data.Add(c.GetProperty("from").GetString()!, c.GetProperty("to").GetString()!);
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(ValidCases))]
    public void Valid_texts_match_expected_format(string text, string format)
    {
        var expected = format == "mercosul" ? PlateFormat.Mercosul : PlateFormat.Legacy;
        Assert.Equal(expected, PlateFormats.Detect(text));
    }

    [Theory]
    [MemberData(nameof(InvalidCases))]
    public void Invalid_texts_match_no_format(string text)
    {
        Assert.Null(PlateFormats.Detect(text));
    }

    [Theory]
    [MemberData(nameof(ToMercosulCases))]
    public void ToMercosul_matches_fixture(string from, string to)
    {
        Assert.Equal(to, LicensePlate.Parse(from).ToMercosul().Value);
    }
}

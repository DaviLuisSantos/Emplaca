using System.Diagnostics.CodeAnalysis;

namespace Emplaca.Core;

/// <summary>A syntactically valid Brazilian license plate.</summary>
public readonly record struct LicensePlate
{
    private LicensePlate(string value, PlateFormat format)
    {
        Value = value;
        Format = format;
    }

    /// <summary>Normalized plate text: 7 uppercase characters, no separators (e.g. "ABC1D23").</summary>
    public string Value { get; }

    /// <summary>Layout of the plate.</summary>
    public PlateFormat Format { get; }

    /// <summary>
    /// Parses free text such as "abc-1234" or "ABC 1D23". Separators and whitespace are ignored;
    /// no character substitution is attempted (use <see cref="PlateDecoder"/> for that).
    /// </summary>
    public static bool TryParse([NotNullWhen(true)] string? text, out LicensePlate plate)
    {
        plate = default;
        if (text is null) return false;

        var normalized = Normalize(text);
        var format = PlateFormats.Detect(normalized);
        if (format is null) return false;

        plate = new LicensePlate(normalized, format.Value);
        return true;
    }

    /// <summary>Parses free text, throwing <see cref="FormatException"/> when it is not a valid plate.</summary>
    public static LicensePlate Parse(string text) =>
        TryParse(text, out var plate) ? plate : throw new FormatException($"'{text}' is not a valid Brazilian license plate.");

    /// <summary>
    /// Returns the Mercosul equivalent of this plate. Legacy plates are converted by replacing the
    /// 5th character (a digit 0-9) with the letter A-J, as done by DENATRAN when a vehicle is re-plated.
    /// Mercosul plates are returned unchanged.
    /// </summary>
    public LicensePlate ToMercosul()
    {
        if (Format == PlateFormat.Mercosul) return this;

        Span<char> chars = stackalloc char[PlateFormats.Length];
        Value.AsSpan().CopyTo(chars);
        chars[4] = (char)('A' + (chars[4] - '0'));
        return new LicensePlate(new string(chars), PlateFormat.Mercosul);
    }

    /// <summary>
    /// True if both plates identify the same vehicle registration, accounting for the Legacy → Mercosul conversion
    /// (e.g. ABC1234 and ABC1C34).
    /// </summary>
    public bool IsEquivalentTo(LicensePlate other) =>
        Value is not null && other.Value is not null && ToMercosul().Value == other.ToMercosul().Value;

    /// <summary>Human-friendly form: "ABC-1234" for legacy plates, "ABC1D23" for Mercosul.</summary>
    public string ToDisplayString() =>
        Format == PlateFormat.Legacy ? string.Concat(Value.AsSpan(0, 3), "-", Value.AsSpan(3)) : Value;

    /// <inheritdoc />
    public override string ToString() => Value ?? string.Empty;

    /// <summary>Uppercases and strips every character that is not an ASCII letter or digit.</summary>
    public static string Normalize(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        return string.Create(CountAlphanumeric(text), text, static (span, source) =>
        {
            var j = 0;
            foreach (var c in source)
            {
                if (PlateAlphabet.IndexOf(c) >= 0) span[j++] = char.ToUpperInvariant(c);
            }
        });
    }

    private static int CountAlphanumeric(string text)
    {
        var count = 0;
        foreach (var c in text)
        {
            if (PlateAlphabet.IndexOf(c) >= 0) count++;
        }
        return count;
    }

    internal static LicensePlate CreateUnchecked(string value, PlateFormat format) => new(value, format);
}

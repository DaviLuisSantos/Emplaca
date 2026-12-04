namespace Emplaca.Core;

/// <summary>Brazilian license plate layouts supported by the decoder.</summary>
public enum PlateFormat
{
    /// <summary>Pre-Mercosul grey plate: <c>LLL0000</c> (e.g. ABC1234).</summary>
    Legacy,

    /// <summary>Mercosul plate: <c>LLL0L00</c> (e.g. ABC1D23).</summary>
    Mercosul,
}

/// <summary>Positional layout of each <see cref="PlateFormat"/>.</summary>
public static class PlateFormats
{
    /// <summary>Number of characters in every supported Brazilian plate.</summary>
    public const int Length = 7;

    /// <summary>All supported formats.</summary>
    public static IReadOnlyList<PlateFormat> All { get; } = [PlateFormat.Legacy, PlateFormat.Mercosul];

    private static readonly SlotKind[] LegacySlots =
        [SlotKind.Letter, SlotKind.Letter, SlotKind.Letter, SlotKind.Digit, SlotKind.Digit, SlotKind.Digit, SlotKind.Digit];

    private static readonly SlotKind[] MercosulSlots =
        [SlotKind.Letter, SlotKind.Letter, SlotKind.Letter, SlotKind.Digit, SlotKind.Letter, SlotKind.Digit, SlotKind.Digit];

    /// <summary>Slot kinds for each of the 7 positions of <paramref name="format"/>.</summary>
    public static ReadOnlySpan<SlotKind> SlotsOf(PlateFormat format) => format switch
    {
        PlateFormat.Legacy => LegacySlots,
        PlateFormat.Mercosul => MercosulSlots,
        _ => throw new ArgumentOutOfRangeException(nameof(format), format, null),
    };

    /// <summary>True if <paramref name="text"/> (already normalized, uppercase, no separators) matches <paramref name="format"/>.</summary>
    public static bool IsMatch(ReadOnlySpan<char> text, PlateFormat format)
    {
        if (text.Length != Length) return false;
        var slots = SlotsOf(format);
        for (var i = 0; i < Length; i++)
        {
            if (!PlateAlphabet.Matches(text[i], slots[i])) return false;
        }
        return true;
    }

    /// <summary>Returns the format matched by <paramref name="text"/>, or null if none.</summary>
    public static PlateFormat? Detect(ReadOnlySpan<char> text)
    {
        foreach (var format in All)
        {
            if (IsMatch(text, format)) return format;
        }
        return null;
    }
}

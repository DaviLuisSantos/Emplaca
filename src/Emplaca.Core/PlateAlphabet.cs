namespace Emplaca.Core;

/// <summary>
/// The fixed character set used by recognizers and the decoder: digits 0-9 followed by letters A-Z.
/// Recognizer outputs must be mapped to this index order before being handed to the decoder.
/// </summary>
public static class PlateAlphabet
{
    /// <summary>All symbols, in index order.</summary>
    public const string Symbols = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

    /// <summary>Number of symbols (36).</summary>
    public const int Size = 36;

    /// <summary>Index of the first letter ('A').</summary>
    public const int FirstLetterIndex = 10;

    /// <summary>Returns the index of <paramref name="c"/> (case-insensitive), or -1 if it is not in the alphabet.</summary>
    public static int IndexOf(char c)
    {
        if (c is >= '0' and <= '9') return c - '0';
        if (c is >= 'A' and <= 'Z') return FirstLetterIndex + (c - 'A');
        if (c is >= 'a' and <= 'z') return FirstLetterIndex + (c - 'a');
        return -1;
    }

    /// <summary>Returns the symbol at <paramref name="index"/>.</summary>
    public static char CharAt(int index) => Symbols[index];

    /// <summary>True if <paramref name="c"/> is an uppercase ASCII letter.</summary>
    public static bool IsLetter(char c) => c is >= 'A' and <= 'Z';

    /// <summary>True if <paramref name="c"/> is an ASCII digit.</summary>
    public static bool IsDigit(char c) => c is >= '0' and <= '9';

    /// <summary>True if <paramref name="c"/> belongs to <paramref name="slot"/>.</summary>
    public static bool Matches(char c, SlotKind slot) => slot == SlotKind.Letter ? IsLetter(c) : IsDigit(c);

    /// <summary>Index range [start, end) of the symbols allowed in <paramref name="slot"/>.</summary>
    internal static (int Start, int End) RangeOf(SlotKind slot) =>
        slot == SlotKind.Letter ? (FirstLetterIndex, Size) : (0, FirstLetterIndex);
}

/// <summary>Kind of character allowed at a plate position.</summary>
public enum SlotKind
{
    /// <summary>A-Z.</summary>
    Letter,

    /// <summary>0-9.</summary>
    Digit,
}

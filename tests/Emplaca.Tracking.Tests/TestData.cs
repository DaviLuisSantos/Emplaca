using Emplaca.Core;

namespace Emplaca.Tracking.Tests;

internal static class TestData
{
    /// <summary>
    /// Distributions for <paramref name="text"/> where each character has probability <paramref name="confidence"/> and the rest
    /// is spread evenly; <paramref name="doubts"/> maps a position to (alternative symbol, probability of the alternative).
    /// </summary>
    public static CharDistribution[] Distributions(string text, float confidence = 0.97f, params (int Position, char Alternative, float P)[] doubts)
    {
        var result = new CharDistribution[text.Length];
        for (var k = 0; k < text.Length; k++)
        {
            var p = new float[PlateAlphabet.Size];
            var rest = (1f - confidence) / (PlateAlphabet.Size - 1);
            Array.Fill(p, rest);
            p[PlateAlphabet.IndexOf(text[k])] = confidence;

            foreach (var (position, alternative, alternativeP) in doubts.Where(d => d.Position == k))
            {
                var truth = PlateAlphabet.IndexOf(text[k]);
                var alt = PlateAlphabet.IndexOf(alternative);
                p[alt] = alternativeP;
                p[truth] = 1f - alternativeP - rest * (PlateAlphabet.Size - 2);
            }
            result[k] = CharDistribution.FromProbabilities(p);
        }
        return result;
    }

    public static PlateReading Reading(string text, float x, float y, float width = 100, float confidence = 0.95f,
        float charConfidence = 0.97f, params (int Position, char Alternative, float P)[] doubts)
    {
        var distributions = Distributions(text, charConfidence, doubts);
        var detection = new PlateDetection(x, y, width, width / 3.1f, confidence);
        return new PlateReading(detection, new PlateDecoder().Decode(distributions), distributions);
    }

    public static string Text(this PlateDecodeResult result) => result.Plate?.Value ?? "(none)";
}

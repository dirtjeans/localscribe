using System.Diagnostics;
using LocalScribe.Core.Archive;
using LocalScribe.Core.Audio;
using LocalScribe.Core.Hardware;
using LocalScribe.Core.Pipeline;
using LocalScribe.Core.Transcription;
using LocalScribe.Onnx;

namespace LocalScribe.Doctor;

/// <summary>
/// Implements <c>--hint-trial &lt;file&gt; --terms &lt;list&gt;</c>: reads every window of a recording
/// cold, then with terms in Whisper's prompt slot, and prints every word that changed.
/// <para>
/// Two ways of choosing the terms are compared, because the slot is small and the list is not.
/// "Top" gives every window the same terms, as many from the head of the list as fit. "Matched"
/// puts the terms that sound like something in a window's cold reading first, and leaves windows
/// with none alone, which is what lets a list be longer than the slot.
/// </para>
/// </summary>
internal static class HintTrialCommand
{
    private sealed class Recorder(ITranscriber inner) : ITranscriber
    {
        public List<AudioChunk> Chunks { get; } = [];

        public string Description => inner.Description;

        public Task<IReadOnlyList<TranscriptSegment>> TranscribeChunkAsync(
            AudioChunk chunk, CancellationToken cancellationToken = default)
        {
            Chunks.Add(chunk);
            return inner.TranscribeChunkAsync(chunk, cancellationToken);
        }

        public void Dispose()
        {
        }
    }

    public static int Run(
        string path, string termsPath, string modelRoot, DeviceCapabilities capabilities, ExecutionPlan plan, int budget)
    {
        if (!File.Exists(termsPath))
        {
            Console.Error.WriteLine("--hint-trial needs --terms <file>, one term to a line.");
            return 1;
        }

        var terms = File.ReadAllLines(termsPath).Select(l => l.Trim())
            .Where(l => l.Length > 0 && l[0] != '#').Distinct().ToList();

        var audio = TranscriptArchive.IsArchive(path) ? TranscriptArchive.Load(path).Audio! : WavReader.Read(path);
        audio.EnsureWhisperFormat();

        using var whisper = WhisperOnnxTranscriber.Load(
            Core.Models.ModelLayout.Locate(modelRoot, capabilities.Family, plan.Encoder.Device, plan.WhisperModel)
                ?? throw new DirectoryNotFoundException($"No Whisper weights under {modelRoot}."),
            plan);

        // The pipeline decides where windows start, so its windows are the ones worth testing.
        var recorder = new Recorder(whisper);
        _ = new TranscriptionPipeline(recorder).TranscribeAsync(audio).GetAwaiter().GetResult();

        Console.WriteLine($"{Path.GetFileName(path)}: {recorder.Chunks.Count} windows, {terms.Count} terms, {whisper.Description}");

        // Counted at three characters a token, which errs on the side of fitting.
        var top = Hint(terms, budget);
        Console.WriteLine($"Top hint: {top}");
        Console.WriteLine();

        var (coldSeconds, topSeconds, matchedSeconds, matchedWindows) = (0.0, 0.0, 0.0, 0);

        foreach (var chunk in recorder.Chunks.Where(c => !c.IsMostlyPadding))
        {
            var (cold, coldTime) = Timed(() => whisper.ReadWithHint(chunk, null));
            coldSeconds += coldTime;

            var (topRead, topTime) = Timed(() => whisper.ReadWithHint(chunk, top));
            topSeconds += topTime;

            var lines = new List<string>();
            lines.AddRange(Differences(cold.Text, topRead.Text)
                .Where(d => d.Before.Length + d.After.Length >= 6)
                .Select(d => $"top, whole    {string.Join(' ', d.Before)} -> {string.Join(' ', d.After)}"));
            lines.AddRange(Splice(cold.Text, topRead.Text, terms, terms).Select(t => "TOP TAKES     " + t));

            var matches = Matches(cold.Text, terms, whisper.KnowsWhole);
            if (matches.Count > 0)
            {
                matchedWindows++;

                // The room the matches leave goes to the head of the list: "Illumio" named once
                // was not enough to turn "Lumio" into it, and named several times it was.
                string[] offered = [.. matches.Select(m => m.Term).Concat(terms).Distinct()];
                var (read, time) = Timed(() => whisper.ReadWithHint(chunk, Hint(offered, budget)));
                matchedSeconds += time;

                lines.Add("sounds like   " + string.Join("; ", matches.Select(m => $"{m.Heard} ~ {m.Term} {m.Score:F2}")));
                lines.AddRange(Splice(cold.Text, read.Text, offered, terms).Select(t => "MATCHED TAKES " + t));
            }

            Console.WriteLine($"[{TimeSpan.FromSeconds(chunk.StartSeconds):hh\\:mm\\:ss}] "
                + $"cold {cold.ReadTokens} tokens, top {topRead.HintTokens}+{topRead.ReadTokens}");
            lines.ForEach(l => Console.WriteLine("    " + l));
        }

        Console.WriteLine();
        Console.WriteLine($"Cold {coldSeconds:F1} s, top {topSeconds:F1} s, "
            + $"matched {matchedSeconds:F1} s extra over {matchedWindows} windows.");
        return 0;
    }

    private static (T, double) Timed<T>(Func<T> work)
    {
        var watch = Stopwatch.StartNew();
        var result = work();
        return (result, watch.Elapsed.TotalSeconds);
    }

    private static string Hint(IReadOnlyList<string> terms, int budget)
    {
        var text = string.Empty;
        foreach (var term in terms)
        {
            var longer = text.Length == 0 ? " " + term : text + ", " + term;
            if (longer.Length > budget * 3)
            {
                break;
            }

            text = longer;
        }

        return text + ".";
    }

    /// <summary>
    /// Terms that sound like something in a reading without being it. Loose on purpose: a false
    /// match costs one more decode, and what that decode may change is checked again by Splice.
    /// </summary>
    private static List<(string Heard, string Term, double Score)> Matches(string text, List<string> terms, Func<string, bool> ordinary)
    {
        var words = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var found = new List<(string, string, double)>();
        var listed = terms.Select(Letters).ToHashSet();

        foreach (var term in terms)
        {
            var wanted = term.Split(' ').Select(Letters).ToArray();
            var size = wanted.Length;
            (string Heard, string Term, double Score) best = default;

            // The whole term, a word more or fewer than it has, and then each long word of it
            // alone, since people are mostly called by one name.
            for (var at = 0; at < words.Length; at++)
            {
                for (var count = Math.Max(1, size - 1); count <= size + 1 && at + count <= words.Length; count++)
                {
                    Consider(words[at..(at + count)], wanted);
                }

                if (size > 1)
                {
                    foreach (var part in wanted.Where(w => w.Length >= 6))
                    {
                        Consider([words[at]], [part]);
                    }
                }
            }

            if (best.Score >= 0.65)
            {
                found.Add(best);
            }

            void Consider(string[] span, string[] target)
            {
                // What already spells a listed term is right, however close it is to another:
                // "Black Hat" the conference is one letter from "BlackCat" the ransomware.
                if (listed.Contains(Letters(string.Concat(span))) || span.All(w => ordinary(Plain(w))))
                {
                    return;
                }

                // Words already right are set aside, so "Illumio. Check" is not a near miss for
                // "Illumio Core" on the strength of the half it got right.
                var heard = span.Select(Letters).ToList();
                var rest = target.ToList();
                foreach (var word in target.Where(heard.Remove))
                {
                    rest.Remove(word);
                }

                var left = string.Concat(rest);
                if (left.Length < 5 || heard.Count == 0)
                {
                    return;
                }

                var score = Alike(string.Concat(heard), left);
                if (score > best.Score)
                {
                    best = (string.Join(' ', span), term, score);
                }
            }
        }

        // One term for each thing heard, the earliest listed on a tie. "Lumio" is as close to every
        // product name that starts with Illumio, and eight of those left no room for the next name.
        return [.. found.OrderByDescending(f => f.Item3).DistinctBy(f => Plain(f.Item1)).Take(8)];
    }

    /// <summary>
    /// The cold reading with only the hinted terms taken from the hinted one. A hint also moves
    /// where a reading starts and stops, and can drop whole sentences, so nothing else is taken.
    /// </summary>
    private static List<string> Splice(string cold, string hinted, IEnumerable<string> hintTerms, List<string> terms)
    {
        var allowed = hintTerms.SelectMany(t => t.Split(' ')).Select(Letters).ToHashSet();
        var listed = terms.Select(Letters).ToHashSet();
        var taken = new List<string>();

        foreach (var (before, after) in Differences(cold, hinted))
        {
            var kept = string.Concat(before.Select(w => Letters(Plain(w))));
            if (kept.Length == 0 || listed.Contains(kept))
            {
                continue;
            }

            // Looked for inside the stretch, not as the whole of it: a hinted reading can add a
            // sentence right beside the name it corrected.
            var offered = after.Select(w => Letters(Plain(w))).ToArray();
            var (best, words) = (0.5, (string[]?)null);

            for (var from = 0; from < offered.Length; from++)
            {
                for (var to = from + 1; to <= offered.Length && allowed.Contains(offered[to - 1]); to++)
                {
                    var joined = string.Concat(offered[from..to]);
                    if (joined != kept && Alike(kept, joined) is var score && score > best)
                    {
                        (best, words) = (score, after[from..to]);
                    }
                }
            }

            if (words is not null)
            {
                taken.Add($"{string.Join(' ', before)} -> {string.Join(' ', words)}");
            }
        }

        return taken;
    }

    /// <summary>
    /// How alike two spellings sound, 0 to 1: edit distance where swapping a vowel for a vowel, or
    /// a consonant for its neighbour, costs less than a full edit.
    /// </summary>
    private static double Alike(string a, string b)
    {
        (a, b) = (Undouble(a), Undouble(b));
        var row = Enumerable.Range(0, b.Length + 1).Select(i => (double)i).ToArray();
        for (var i = 1; i <= a.Length; i++)
        {
            var diagonal = row[0];
            row[0] = i;
            for (var j = 1; j <= b.Length; j++)
            {
                var above = row[j];
                row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), diagonal + Swap(a[i - 1], b[j - 1]));
                diagonal = above;
            }
        }

        return 1 - (row[b.Length] / Math.Max(1, Math.Max(a.Length, b.Length)));

        static string Undouble(string text) =>
            new([.. text.Where((c, i) => i == 0 || text[i - 1] != c)]);

        static double Swap(char x, char y) =>
            x == y ? 0 : Near.Any(set => set.Contains(x) && set.Contains(y)) ? 0.4 : 1;
    }

    private static readonly string[] Near = ["aeiouy", "ckgqx", "bpvfw", "dt", "szcx", "mn", "lr", "jg"];

    /// <summary>A word without its punctuation or possessive.</summary>
    private static string Plain(string word) =>
        word.Trim([.. word.Where(c => !char.IsLetterOrDigit(c))]).Split('\'', '\u2019')[0];

    private static string Letters(string text) =>
        new([.. text.ToLowerInvariant().Where(char.IsLetterOrDigit)]);

    /// <summary>Every stretch of words that differs, aligned by longest common subsequence.</summary>
    private static List<(string[] Before, string[] After)> Differences(string before, string after)
    {
        var a = before.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var b = after.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        var common = new int[a.Length + 1, b.Length + 1];
        var found = new List<(string[], string[])>();

        for (var i = a.Length - 1; i >= 0; i--)
        {
            for (var j = b.Length - 1; j >= 0; j--)
            {
                common[i, j] = Letters(a[i]) == Letters(b[j])
                    ? common[i + 1, j + 1] + 1
                    : Math.Max(common[i + 1, j], common[i, j + 1]);
            }
        }

        var (x, y) = (0, 0);
        while (x < a.Length || y < b.Length)
        {
            var (fromX, fromY) = (x, y);
            while ((x < a.Length || y < b.Length)
                && !(x < a.Length && y < b.Length && Letters(a[x]) == Letters(b[y])))
            {
                if (y >= b.Length || (x < a.Length && common[x + 1, y] >= common[x, y + 1]))
                {
                    x++;
                }
                else
                {
                    y++;
                }
            }

            if (x > fromX || y > fromY)
            {
                found.Add((a[fromX..x], b[fromY..y]));
            }
            else
            {
                x++;
                y++;
            }
        }

        return found;
    }
}

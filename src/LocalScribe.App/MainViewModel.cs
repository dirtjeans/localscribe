using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Text;
using LocalScribe.Core.Archive;
using LocalScribe.Core.Alignment;
using LocalScribe.Core.Audio;
using LocalScribe.Core.Diarization;
using LocalScribe.Core.Hardware;
using LocalScribe.Core.Models;
using LocalScribe.Core.Pipeline;
using LocalScribe.Core.Provisioning;
using LocalScribe.Core.Transcription;
using LocalScribe.Onnx;

namespace LocalScribe.App;

/// <summary>
/// Drives the window. Holds no UI types, so the interesting behaviour can be reasoned about
/// (and later tested) without standing up a WinUI host.
/// </summary>
public sealed class MainViewModel : INotifyPropertyChanged, IDisposable
{
    private readonly string _modelRoot;
    private ExecutionPlan? _plan;
    private DeviceCapabilities? _capabilities;
    private CancellationTokenSource? _cancellation;
    private MicrophoneCapture? _microphone;
    private LiveTranscriptionSession? _liveSession;

    /// <summary>
    /// The live transcriber is kept between recordings rather than rebuilt. Opening the QNN
    /// sessions takes about five seconds, and the session does not own it, so re-creating it per
    /// recording both leaked the old one and paid that cost again every time.
    /// </summary>
    private ITranscriber? _transcriber;
    private string? _transcriberKey;
    private readonly SemaphoreSlim _transcriberLock = new(1, 1);
    private bool _modelReady;
    private SessionDiagnostics? _diagnostics;

    /// <summary>
    /// The segments behind the displayed text. Kept because the transcript is no longer just a
    /// string: paragraphs, export formats and clicking a line to hear it all need the timings.
    /// </summary>
    private IReadOnlyList<TranscriptSegment> _segments = [];

    /// <summary>
    /// Everything the microphone delivered this session, so a finished recording can be played
    /// back and its transcript clicked through. A recording has no file to re-open, so if this
    /// is not kept the audio is gone the moment capture stops.
    /// </summary>
    private List<float>? _liveCapture;

    /// <summary>
    /// The audio behind the current transcript, and the segments as the transcriber returned
    /// them, before any speaker was attached. Kept so diarization can be run again with a
    /// different answer without transcribing anything twice — and run from the original
    /// segments, since attribution splits them and splitting an already-split transcript
    /// compounds whatever the first attempt got wrong.
    /// </summary>
    private PcmAudio? _audio;
    private IReadOnlyList<TranscriptSegment> _segmentsBeforeSpeakers = [];

    private string _status = "Starting up…";
    private string _hardwareSummary = string.Empty;
    private string _transcript = string.Empty;
    private string _provisionalText = string.Empty;
    private string _summary = string.Empty;
    private double _progress;
    private bool _busy;
    private bool _recording;
    private bool _preparing;
    private bool _warming;

    public MainViewModel(
        string? modelRoot = null,
        Func<ExecutionPlan, string?, ITranscriber>? openTranscriber = null)
    {
        _modelRoot = modelRoot ?? Path.Combine(AppContext.BaseDirectory, "models");
        _openTranscriber = openTranscriber;

        // LOCALSCRIBE_PACE=balanced (or another stop) for a measurement, without touching the
        // choice the user saved: comparisons are made at Balanced, whatever the slider says.
        _pace = Environment.GetEnvironmentVariable("LOCALSCRIBE_PACE") is { Length: > 0 } pace
            ? WorkPaces.Parse(pace)
            : WorkPaces.Read(WorkPaces.DefaultPath);
    }

    /// <summary>
    /// How much of the machine a transcription may use, from the pace slider.
    /// <para>
    /// Applied to the plan rather than stored beside it, so every stage that reads the plan —
    /// the speech model, the aligner, the diarizer — follows the slider without knowing it
    /// exists. Takes effect from the next piece of work: a run in progress keeps the sessions
    /// it opened, and the speech model is reopened only when something actually asks for it.
    /// </para>
    /// </summary>
    public WorkPace Pace
    {
        get => _pace;
        set
        {
            if (_pace == value)
            {
                return;
            }

            _pace = value;
            WorkPaces.Write(WorkPaces.DefaultPath, value);

            if (_basePlan is { } planned)
            {
                _plan = Paced(planned);
            }

            Raise(nameof(Pace));
            Raise(nameof(PaceDescription));
        }
    }

    /// <summary>What the current pace will do on this machine, for under the slider.</summary>
    public string PaceDescription =>
        _plan is { } plan ? WorkPaces.Describe(_pace, plan, Cores) : string.Empty;

    private WorkPace _pace;

    /// <summary>The planner's answer before the pace is applied, kept so the slider can move back.</summary>
    private ExecutionPlan? _basePlan;

    private int Cores => Math.Max(1, _capabilities?.PerformanceCoreCount ?? Environment.ProcessorCount);

    /// <summary>
    /// At or below this much memory, nothing large is kept resident for later. On a 16 GB M2
    /// an hour-long recording once swapped 6.7 GB, and a scan that finishes in under forty
    /// minutes alone was still crawling at an hour and forty-eight.
    /// </summary>
    private const int TightMemoryAtOrBelowGib = 16;

    private bool MemoryIsTight =>
        _capabilities is { TotalMemoryGib: > 0 and <= TightMemoryAtOrBelowGib };

    /// <summary>The roster line, rebuilt from whatever is currently loaded.</summary>
    private void RefreshRoster()
    {
        if (_transcriber is { } loaded)
        {
            HardwareSummary = RosterSummary(loaded.Description);
        }
        else
        {
            AnnounceHardware();
        }
    }

        private ExecutionPlan Paced(ExecutionPlan plan) => WorkPaces.Apply(plan, _pace, Cores);

    /// <summary>
    /// The most speakers the "How many speakers?" question should offer. Nemotron has eight
    /// output channels; offering ten would promise something it cannot do.
    /// </summary>
    public int MostSpeakers => SpeakerEngines.MostSpeakers(SpeakerEngines.Current);

    /// <summary>
    /// How a transcriber is opened for a plan, given the resolved ONNX model directory (null
    /// when none is installed). Injected so the macOS app can choose whisper.cpp; left null,
    /// the ONNX engine loads exactly as it always has. This is the one seam the view model
    /// offers a platform, and it is a constructor argument rather than a virtual because
    /// everything else in here is deliberately platform-blind.
    /// </summary>
    private readonly Func<ExecutionPlan, string?, ITranscriber>? _openTranscriber;

    public event PropertyChangedEventHandler? PropertyChanged;

    /// <summary>
    /// True while the model is loading at startup and nothing has asked for it yet.
    /// <para>
    /// Its own state rather than a flavour of <see cref="IsPreparing"/>. Preparing means the user
    /// pressed record and must not speak; warming up means the app is getting itself ready and
    /// the user can do as they please. Both wait for the same load, and telling someone to hold
    /// still when they have not asked for anything is a different and worse message.
    /// </para>
    /// </summary>
    public bool IsWarmingUp
    {
        get => _warming;
        private set => Set(ref _warming, value);
    }

    /// <summary>True once the model is loaded and a recording can start immediately.</summary>
    public bool IsModelReady
    {
        get => _modelReady;
        private set => Set(ref _modelReady, value);
    }

    /// <summary>Plays back whatever was last transcribed, so a line can be clicked and heard.</summary>
    public TranscriptPlayer Player { get; } = new();

    /// <summary>
    /// The loaded audio reduced to peaks for drawing. Computed here because the view model owns
    /// the samples; the window owns only how wide to draw them.
    /// </summary>
    public float[] WaveformPeaks(int buckets) => Player.Peaks(buckets);

    /// <summary>The transcript grouped into paragraphs, which is what the window shows.</summary>
    public IReadOnlyList<TranscriptParagraph> Paragraphs { get; private set; } = [];

    /// <summary>True when there is a transcript to copy, save or discard.</summary>
    public bool HasTranscript => _segments.Count > 0;

    /// <summary>Where the transcript came from, used to name an export.</summary>
    public string SourceName { get; private set; } = "Transcript";

    /// <summary>
    /// Replaces the transcript and everything derived from it. One place, so the paragraphs, the
    /// flat text and the export never disagree about what the transcript currently is.
    /// </summary>
    private bool _labelsLogged;
    private bool _clickableLogged;

    private void SetTranscript(IReadOnlyList<TranscriptSegment> segments)
    {
        // Anything that changes the transcript makes the copy on disk stale — a fresh
        // transcription, a renamed speaker, a new speaker search all arrive here. Opening and
        // saving mark it clean again themselves.
        _savedToDisk = false;

        _segments = segments;

        // Last, on every rebuild: _segments stays as heard, because that is what the word times
        // are kept against and what every later rebuild starts from.
        lock (_correctionsGate)
        {
            _spelled = Spelled(segments);
            _corrected = _corrections.Apply(segments, _spelled);
        }

        Paragraphs = TranscriptFormatter.Paragraphs(_corrected.Shown);
        Transcript = TranscriptFormatter.ToPlainText(Paragraphs);

        // The two moments that decide when a running transcript becomes usable, logged once
        // per run so the order of the lanes can be judged by when the user gets something,
        // not by when the run ends.
        if (IsBusy)
        {
            if (!_labelsLogged && segments.Any(segment => segment.Speaker is not null))
            {
                _labelsLogged = true;
                Stage($"labels on screen: {DistinctSpeakers(segments)} speakers");
            }

            if (!_clickableLogged && segments.Any(IsTimed))
            {
                _clickableLogged = true;
                Stage("first words clickable");
            }
        }

        // Counted here rather than where diarization finishes, so that renaming keeps it honest:
        // merging two labels that were the same person really is one speaker fewer, and the
        // badge should say so the moment it happens.
        SpeakerCount = DistinctSpeakers(segments);

        Raise(nameof(Paragraphs));
        Raise(nameof(HasTranscript));
        Raise(nameof(ProgressHint));
    }

    /// <summary>
    /// Saves the transcript and the recording it came from as one file.
    /// <para>
    /// The only format that keeps what the app is for. Text alone loses the half that makes it
    /// useful — clicking a line to hear it, dragging the waveform and watching the words follow,
    /// correcting a speaker by listening again — because all of that needs the audio and the
    /// timings together. And a recording made in the app existed nowhere but memory until now,
    /// so closing the window destroyed the one thing the user could not recreate.
    /// </para>
    /// </summary>
    public void SaveArchive(string path)
    {
        if (_audio is not { } audio)
        {
            throw new InvalidOperationException("There is no recording to save.");
        }

        TranscriptArchive.Save(path, audio, _corrected.Shown, SourceName);
        _savedToDisk = true;
    }

    /// <summary>Opens a saved transcript, audio and all.</summary>
    public void OpenArchive(string path)
    {
        // Whatever was waiting for the model is not wanted now. A saved transcript needs no model
        // at all, so it opens straight away — and having it replaced moments later by a file the
        // reader had given up on would be its own kind of wrong.
        _waitingFor = null;

        var contents = TranscriptArchive.Load(path);

        Discard();

        _audio = contents.Audio;
        _segmentsBeforeSpeakers = contents.Segments;

        SourceName = contents.Manifest.SourceName is { Length: > 0 } name
            ? name
            : Path.GetFileNameWithoutExtension(path);

        // Saved as the reader left it, put-back names and all, so it is not gone over again.
        lock (_correctionsGate)
        {
            _spellTerms = false;
        }

        SetTranscript(contents.Segments);
        RecordSpans(contents.Segments);
        Player.Load(contents.Audio);

        Status = $"Opened {SourceName}. {contents.Segments.Count} segment(s), "
            + $"{TimeSpan.FromSeconds(contents.Audio.DurationSeconds):mm\\:ss} of audio.";

        // What was just loaded is exactly what is on disk. Editing it makes it unsaved again.
        _savedToDisk = true;
    }

    /// <summary>True when there is something worth saving as an archive.</summary>
    public bool CanSaveArchive => _audio is not null && _segments.Count > 0;

    /// <summary>
    /// True when closing the window would lose something. A transcript that was opened from a
    /// file and left alone is already safe; one that was transcribed, recorded, or edited here
    /// exists nowhere else until it is saved.
    /// </summary>
    public bool HasUnsavedWork => CanSaveArchive && !_savedToDisk;

    /// <summary>Whether the transcript as it stands matches a file on disk.</summary>
    private bool _savedToDisk;

    /// <summary>
    /// When each word of a paragraph was said, so one can be clicked and heard.
    /// <para>
    /// Estimated rather than measured. Whisper times whole segments, and the proper way to get
    /// words — aligning them against the decoder's cross-attention — needs weights these
    /// exported graphs do not emit. What is available is the loudness of the recording, which
    /// shows where the pauses are, so the words are shared out across the speech rather than
    /// across the clock.
    /// </para>
    /// </summary>
    public IReadOnlyList<WordTimings.Word> WordsIn(IReadOnlyList<TranscriptSegment> segments)
    {
        ArgumentNullException.ThrowIfNull(segments);

        if (_audio is not { } audio)
        {
            return [];
        }

        var words = new List<WordTimings.Word>();

        foreach (var segment in segments)
        {
            // Measured where the aligner has been over this segment, estimated where it has not.
            // Read from a table rather than run here: this is called for every paragraph that
            // scrolls into view, and a third of a second of model time per paragraph would make
            // the transcript unusable to scroll.
            var heard = _corrected.HeardOf(segment);
            words.AddRange(_corrected.Retimed(segment, Aligned(heard) ?? WordTimings.For(audio, heard)));
        }

        return words;
    }

    /// <summary>
    /// The measured times for a segment, or null when there are none to be had.
    /// <para>
    /// Found by when the words were said rather than by which segment they came from, because by
    /// the time a segment reaches the reader it is often not the segment that was aligned.
    /// Attaching speakers divides any segment that spans a turn, so thirty transcribed segments
    /// became thirty-eight displayed ones — and the ten that changed were the long early ones,
    /// exactly where an estimate is at its worst. Keyed by identity they all missed, and the
    /// transcript quietly followed the estimate instead.
    /// </para>
    /// <para>
    /// The words themselves come from the segment, not from the alignment; only the times are
    /// borrowed. If the two disagree about how many words there are, they cannot be paired at
    /// all and the estimate stands.
    /// </para>
    /// </summary>
    private IReadOnlyList<WordTimings.Word>? Aligned(TranscriptSegment segment)
    {
        var own = Split(segment.Text);
        if (own.Count == 0)
        {
            return null;
        }

        lock (_alignedGate)
        {
            if (_alignedFor.TryGetValue(segment, out var measured))
            {
                return MeasuredWords.Pair(measured, own);
            }

            return _interimFor.TryGetValue(segment, out var divided)
                ? MeasuredWords.Pair(divided, own)
                : HeardLocked(segment);
        }
    }

    /// <summary>Every word the transcriber heard this run, with its own times; see HeardWordPlacement.</summary>
    private IReadOnlyList<WordTimings.Word> _heardWords = [];

    /// <summary>
    /// Heard-word placements already worked out, for the heard list they were worked out
    /// from. The window asks for a segment's words every time a paragraph scrolls into view;
    /// a match is cheap, but not free over an hour of heard words.
    /// </summary>
    private readonly Dictionary<TranscriptSegment, IReadOnlyList<WordTimings.Word>?> _heardFor = [];

    /// <summary>
    /// The transcriber's own word times for a segment the scan has not measured, or null.
    /// These are what make the transcript clickable as it streams; the scan's words replace
    /// them segment by segment as it reaches each one, because measured always wins above.
    /// </summary>
    private IReadOnlyList<WordTimings.Word>? HeardLocked(TranscriptSegment segment)
    {
        if (_heardWords.Count == 0)
        {
            return null;
        }

        if (!_heardFor.TryGetValue(segment, out var placed))
        {
            placed = HeardWordPlacement.Place(segment, _heardWords);
            _heardFor[segment] = placed;
        }

        return placed;
    }

    /// <summary>Adopts the transcriber's latest heard words, dropping placements made from older ones.</summary>
    private void HearFrom(ITranscriber transcriber)
    {
        var heard = transcriber.HeardWords;

        lock (_alignedGate)
        {
            if (ReferenceEquals(heard, _heardWords))
            {
                return;
            }

            _heardWords = heard;
            _heardFor.Clear();
        }
    }

    private void ForgetHeard()
    {
        lock (_alignedGate)
        {
            _heardWords = [];
            _heardFor.Clear();
        }
    }

    private readonly object _interimGate = new();

    /// <summary>The user's names for this run's voices; guarded by the interim gate.</summary>
    private readonly SpeakerNames _names = new();

    private void ForgetNames()
    {
        lock (_interimGate)
        {
            _names.Clear();
        }
    }

    private readonly object _correctionsGate = new();

    /// <summary>The user's corrections to this recording's words; guarded by the corrections gate.</summary>
    private readonly WordCorrections _corrections = new();

    /// <summary>The transcript as the reader sees it, and the way back to it as heard.</summary>
    private volatile WordCorrections.Corrected _corrected = WordCorrections.Corrected.None;

    private void ForgetCorrections()
    {
        lock (_correctionsGate)
        {
            _corrections.Clear();
            _putBack.Clear();
            _spelled = [];
            _spellTerms = true;
            _spellingTime = TimeSpan.Zero;
        }
    }

    /// <summary>The user's list of names, as typed, and the fixes it makes; guarded by the corrections gate.</summary>
    private string _terms = TermSpelling.Read(TermSpelling.DefaultPath);

    private bool _termsOn = TermSpelling.ReadOn(TermSpelling.DefaultPath);
    private bool _spellTerms = true;
    private TermSpelling? _spelling;
    private Func<string, bool>? _knowsWhole;
    private IReadOnlyList<TermSpelling.Fix> _spelled = [];
    private readonly HashSet<string> _putBack = new(StringComparer.Ordinal);
    private TimeSpan _spellingTime;

    /// <summary>The list of names and terms, as the user typed it.</summary>
    public string Terms => _terms;

    /// <summary>Whether the list is used.</summary>
    public bool TermsOn => _termsOn;

    /// <summary>
    /// What the list has changed in this transcript: the spelling as heard, as listed, whether it
    /// stands or was put back, and in how many places.
    /// </summary>
    public IReadOnlyList<(string Wrong, string Right, bool Stands, int Places)> TermFixes
    {
        get
        {
            lock (_correctionsGate)
            {
                if (!_termsOn)
                {
                    return [];
                }

                return
                [
                    .. FixesFromList(_segments).Select(fix => (
                        fix.Wrong, fix.Right, !_putBack.Contains(fix.Wrong),
                        WordCorrections.Occurrences(fix.Wrong, _segments))),
                ];
            }
        }
    }

    /// <summary>Takes a new list, or the same one switched on or off, and applies it to what is on screen.</summary>
    /// <param name="terms">The list as typed.</param>
    /// <param name="on">Whether to use it.</param>
    /// <param name="putBack">Spellings to leave as they were heard, in this recording.</param>
    public void SetTerms(string terms, bool on, IReadOnlyCollection<string> putBack)
    {
        ArgumentNullException.ThrowIfNull(terms);
        ArgumentNullException.ThrowIfNull(putBack);

        var saved = TermSpelling.Write(TermSpelling.DefaultPath, terms, on);
        bool changed;

        lock (_correctionsGate)
        {
            if (terms != _terms)
            {
                _terms = terms;
                _spelling = null;
            }

            _termsOn = on;
            _putBack.Clear();
            _putBack.UnionWith(putBack);
            changed = !Spelled(_segments).SequenceEqual(_spelled);
        }

        // Only when it makes a difference: a rebuild marks a saved transcript as unsaved.
        if (changed)
        {
            SetTranscript(_segments);
        }

        if (!saved)
        {
            Status = "The list is in use, but could not be saved, so it will be gone next time.";
        }
    }

    /// <summary>The fixes to make in a transcript. Call with the corrections gate held.</summary>
    private IReadOnlyList<TermSpelling.Fix> Spelled(IReadOnlyList<TranscriptSegment> segments) =>
        _termsOn ? [.. FixesFromList(segments).Where(fix => !_putBack.Contains(fix.Wrong))] : [];

    private IReadOnlyList<TermSpelling.Fix> FixesFromList(IReadOnlyList<TranscriptSegment> segments)
    {
        if (!_spellTerms || _knowsWhole is null || segments.Count == 0)
        {
            return [];
        }

        var began = System.Diagnostics.Stopwatch.GetTimestamp();
        _spelling ??= new TermSpelling(TermSpelling.Parse(_terms), _knowsWhole);
        var fixes = _spelling.FixesFor(segments);
        _spellingTime += System.Diagnostics.Stopwatch.GetElapsedTime(began);

        return fixes;
    }

    /// <summary>
    /// True when this window lets a word be corrected, so the hint does not offer what it cannot do.
    /// </summary>
    public bool OffersWordCorrection { get; set; }

    /// <summary>How many places a correction made everywhere would change, as the transcript stands.</summary>
    public int PlacesOf(string words) => WordCorrections.Occurrences(words, _corrected.Shown);

    /// <summary>
    /// Corrects words the transcriber got wrong, in one place or throughout. Kept, like a
    /// speaker's name, so it survives everything still to come in a running transcript: the
    /// windows not yet written carry it as they land, and the scan's times follow it.
    /// </summary>
    /// <param name="wrong">The words as they stand.</param>
    /// <param name="right">What they should say.</param>
    /// <param name="everywhere">True for every place they occur, now and later.</param>
    /// <param name="seconds">Where in the recording the words being corrected were said.</param>
    public void CorrectWords(string wrong, string right, bool everywhere, double seconds)
    {
        ArgumentNullException.ThrowIfNull(wrong);
        ArgumentNullException.ThrowIfNull(right);

        var places = PlacesOf(wrong);

        lock (_correctionsGate)
        {
            var kept = everywhere
                ? _corrections.Everywhere(wrong, right)
                : _corrections.Here(wrong, right, seconds);

            if (!kept)
            {
                return;
            }
        }

        SetTranscript(_segments);

        var name = right.Trim();
        Status = everywhere && places != 1 ? $"Corrected to {name} in {places} places." : $"Corrected to {name}.";
    }

    /// <summary>What the interim publishers last put up, before any speakers were attached.</summary>
    private IReadOnlyList<TranscriptSegment> _interimBase = [];

    /// <summary>Speaker turns found while the scan is still running, or null until then.</summary>
    private IReadOnlyList<SpeakerTurn>? _interimTurns;

    /// <summary>
    /// The words of segments the interim labelling divided between speakers. The pieces are
    /// new records, so neither the scan's table nor the heard placements know them by value.
    /// </summary>
    private readonly Dictionary<TranscriptSegment, IReadOnlyList<WordTimings.Word>> _interimFor = [];

    /// <summary>
    /// Publishes a transcript that is not final yet — the stream, the progressive head, the
    /// timed preview — with speakers attached if the diarizer has already answered.
    /// <para>
    /// The diarizer finishes in seconds and the scan takes minutes, and the speakers used to
    /// wait for the scan because the final assembly divides segments on its measured words.
    /// Heard words are good enough to divide on for a preview: a cut a word early or late is
    /// visible for a minute, then the final assembly replaces it with the measured one.
    /// </para>
    /// </summary>
    private void PublishInterim(IReadOnlyList<TranscriptSegment> segments)
    {
        lock (_interimGate)
        {
            _interimBase = segments;
            SetTranscript(_interimTurns is { } turns ? WithInterimSpeakers(segments, turns) : segments);
        }
    }

    /// <summary>Adopts the diarizer's turns and relabels what is on screen at once.</summary>
    private void ShowInterimSpeakers(IReadOnlyList<SpeakerTurn> turns)
    {
        lock (_interimGate)
        {
            _interimTurns = turns;

            if (_interimBase.Count > 0)
            {
                SetTranscript(WithInterimSpeakers(_interimBase, turns));
            }
        }
    }

    /// <summary>The final assembly owns the transcript from here; nothing interim may publish over it.</summary>
    private void EndInterim()
    {
        lock (_interimGate)
        {
            _interimBase = [];
            _interimTurns = null;

            lock (_alignedGate)
            {
                _interimFor.Clear();
            }
        }
    }

    private IReadOnlyList<TranscriptSegment> WithInterimSpeakers(
        IReadOnlyList<TranscriptSegment> segments,
        IReadOnlyList<SpeakerTurn> turns)
    {
        var timed = segments.Select(segment => new TimedSegment(segment, Aligned(segment) ?? [])).ToList();

        try
        {
            var pieces = WordLevelAttribution.Apply(timed, turns);

            // An untimed segment cannot be divided, and labelling it by whoever held most of it
            // would put one name on a conversation — the Windows transcriber hears no words,
            // and its raw stream is whole thirty-second windows. But one that only one person
            // spoke needs no dividing, and gets its label the moment the diarizer answers:
            // about a third of the windows on the podcast and on a long phone interview, so
            // their labels no longer wait for the scan's timed head. The rest stay unlabelled
            // until their words are timed, as before.
            pieces = [.. pieces.Select(p => p.Words.Count > 0
                ? p
                : p with { Segment = p.Segment with { Speaker = SoleVoice.Of(turns, p.Segment.StartSeconds, p.Segment.EndSeconds) } })];
            pieces = CrosstalkMarks.Apply(pieces, _overlaps);

            // Nemotron already numbers its speakers in order of first arrival in the audio.
            // Renumbering by appearance among the lines labelled so far would not: with lines
            // labelled ahead of the timed head, a voice first seen in one of them would take the
            // next number, and every label would shift when the gap before it filled in. The
            // final assembly renumbers by appearance as always, which almost always gives the
            // same numbers.
            var byVoice = pieces.Select(p => p.Segment).ToList();
            var named = _names.Apply(byVoice, SpeakerEngines.Current == SpeakerEngine.Sortformer
                ? byVoice
                : SpeakerLabels.RenumberByAppearance(byVoice));
            pieces = [.. pieces.Select((p, i) => p with { Segment = named[i] })];

            lock (_alignedGate)
            {
                _interimFor.Clear();

                foreach (var piece in pieces.Where(p => p.Words.Count > 0))
                {
                    _interimFor[piece.Segment] = piece.Words;
                }
            }

            return [.. pieces.Select(p => p.Segment)];
        }
        catch (Exception exception)
        {
            // A preview that cannot be labelled is still a preview.
            LogError(exception);
            return segments;
        }
    }

    /// <summary>
    /// Writes what the marker will actually follow, one line per segment. The aligner's times
    /// have been verified against the audio and the playback clock against a stopwatch, and the
    /// highlight still lags — so the link left unproven is whether the words on screen carry the
    /// measured times at all. Where the table lookup misses, the marker follows a loudness
    /// estimate instead, and nothing anywhere reported which of the two it was doing.
    /// </summary>
    private void RecordSpans(IReadOnlyList<TranscriptSegment> segments)
    {
        if (_audio is not { } audio)
        {
            return;
        }

        try
        {
            var text = new StringBuilder();
            var measured = 0;

            foreach (var segment in segments)
            {
                bool scanned;

                lock (_alignedGate)
                {
                    scanned = _alignedFor.ContainsKey(segment);
                }

                var aligned = Aligned(segment);
                var words = aligned ?? WordTimings.For(audio, segment);

                if (scanned)
                {
                    measured++;
                }

                var span = words.Count > 0
                    ? FormattableString.Invariant(
                        $"words {words[0].StartSeconds,7:F2}-{words[^1].EndSeconds,-7:F2}")
                    : "words none           ";

                var head = segment.Text.Length <= 40 ? segment.Text : segment.Text[..37] + "…";

                text.AppendLine(FormattableString.Invariant(
                    $"{(scanned ? "measured" : aligned is not null ? "heard   " : "ESTIMATE")} {segment.StartSeconds,7:F2}-{segment.EndSeconds,-7:F2} {span} \"{head}\""));
            }

            var header = FormattableString.Invariant(
                $"Displayed word times — {SourceName}{Environment.NewLine}measured {measured} of {segments.Count} segments{Environment.NewLine}{Environment.NewLine}");

            File.WriteAllText(
                Path.Combine(Path.GetTempPath(), "localscribe-spans.txt"),
                header + text);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // A diagnostic that cannot be written is not worth failing the transcript over.
        }
    }

    /// <summary>Whether this segment's words carry measured times, for drawing the boundary.</summary>
    public bool IsTimed(TranscriptSegment segment)
    {
        segment = _corrected.HeardOf(segment);

        lock (_alignedGate)
        {
            return _alignedFor.ContainsKey(segment)
                || _interimFor.ContainsKey(segment)
                || (Split(segment.Text).Count > 0 && HeardLocked(segment) is not null);
        }
    }

    /// <summary>True once any segment on screen carries measured word times.</summary>
    public bool HasMeasuredWords
    {
        get
        {
            lock (_alignedGate)
            {
                return _alignedFor.Count > 0;
            }
        }
    }

    /// <summary>The words of a segment, with where each begins in its text.</summary>
    private static List<WordTimings.Word> Split(string text)
    {
        var words = new List<WordTimings.Word>();
        var at = 0;

        while (at < text.Length)
        {
            while (at < text.Length && char.IsWhiteSpace(text[at]))
            {
                at++;
            }

            if (at >= text.Length)
            {
                break;
            }

            var from = at;
            while (at < text.Length && !char.IsWhiteSpace(text[at]))
            {
                at++;
            }

            words.Add(new WordTimings.Word(text[from..at], 0, 0) { Offset = from });
        }

        return words;
    }

    private readonly object _alignedGate = new();

    /// <summary>What the aligner measured, kept with the segment it was measured for.</summary>
    private readonly Dictionary<TranscriptSegment, IReadOnlyList<WordTimings.Word>> _alignedFor = [];

    /// <summary>
    /// Reads the whole recording through the alignment model, keeping what it made of it.
    /// <para>
    /// This is nearly all the cost of timing words and it needs only the audio. What it cannot do
    /// this early is decide which words go where: attaching a speaker divides segments, so the
    /// transcript it would be aligning against does not exist yet. Only the scores are taken now.
    /// </para>
    /// <para>
    /// The model stays loaded until the words are placed, and is let go immediately afterwards —
    /// it is six hundred megabytes and there is nothing to keep it resident for.
    /// </para>
    /// </summary>
    /// <summary>The growing scan grid; rows before <see cref="_scanFrontierSeconds"/> are final.</summary>
    private AlignmentScores? _scanPartial;

    private double _scanFrontierSeconds;

    private readonly object _frontierGate = new();

    /// <summary>The raw transcript as it streams in, for the progressive pass to time.</summary>
    private IReadOnlyList<TranscriptSegment> _rawSoFar = [];

    /// <summary>
    /// The timed head as last published, and how many raw segments it replaced. Counts, not
    /// clocks: timed bounds come from words and are not strictly monotone, and composing the
    /// view with a time comparison once cut the head short at the first out-of-order end —
    /// stretches that were clickable went grey. Order is law here as everywhere else.
    /// </summary>
    private IReadOnlyList<TranscriptSegment> _timedHead = [];

    private int _timedHeadCovers;

    /// <summary>
    /// How far into the recording clicks already work, or zero when they do not yet. The status
    /// line reads this, and the window uses per-segment timing to draw the same boundary.
    /// </summary>
    public double UsableThroughSeconds { get; private set; }

    /// <summary>
    /// The streamed windows carry honest coarse anchors — window k genuinely covers its thirty
    /// seconds — but the scan's frontier is the hard edge. Text is only timed once its stamps
    /// end this far short of it, so speech spilling a little past its window still has its
    /// frames scanned.
    /// </summary>
    private const double ProgressiveMarginSeconds = 45;

    /// <summary>
    /// True while the transcriber is still streaming windows. The progressive pass outlives the
    /// scan for as long as this holds: on the NPU the scan finishes well before Whisper does,
    /// and the full preview cannot start until the text is complete.
    /// </summary>
    private bool _streamingText;

    /// <summary>
    /// Times the head of the transcript while the scan is still working on the tail.
    /// <para>
    /// The scan fills its grid front to back and the streamed windows arrive front to back, so
    /// every stride of scan progress makes another stretch of transcript alignable. Each pass
    /// re-times the whole eligible prefix — a pass is a sub-second Viterbi walk, so re-running
    /// beats bookkeeping — and publishes a transcript whose head carries measured times while
    /// its tail is still raw. The full preview replaces all of this the moment the scan ends.
    /// </para>
    /// </summary>
    private async Task RunProgressiveTimingAsync(CancellationToken cancellationToken)
    {
        var timedThrough = 0.0;
        var frontierUsed = 0.0;

        try
        {
            while (!cancellationToken.IsCancellationRequested && (_scores is null || _streamingText))
            {
                // Every two seconds until the first head is timed, then every eight. The first
                // timed lines are what make the transcript clickable — and, on Windows, what
                // most of its speaker labels wait for — so finding them a few seconds sooner is
                // worth the extra looks; after that the eight-second stride is the right cost.
                await Task.Delay(TimeSpan.FromSeconds(timedThrough > 0 ? 8 : 2), cancellationToken).ConfigureAwait(true);

                AlignmentScores? grid;
                double frontier;

                // A finished scan while text still streams: everything streamed so far has its
                // frames, so all of it is eligible and the whole grid is the prefix. Measured on
                // the podcast with the NPU scan, the scan ended 45 s before transcription and,
                // with the pass stopping at the scan's end, nothing was clickable until both had.
                var complete = _scores;

                lock (_frontierGate)
                {
                    grid = complete ?? _scanPartial;
                    frontier = complete is not null ? double.PositiveInfinity : _scanFrontierSeconds;
                }

                if (_aligner is not { } aligner || grid is null || frontier < frontierUsed + 30)
                {
                    continue;
                }

                var raws = _rawSoFar;
                var eligible = raws
                    .TakeWhile(segment => complete is not null || segment.EndSeconds <= frontier - ProgressiveMarginSeconds)
                    .ToList();

                if (eligible.Count == 0 || eligible[^1].EndSeconds <= timedThrough)
                {
                    frontierUsed = frontier;
                    continue;
                }

                var prefix = complete ?? grid.Prefix(grid.FrameAt(frontier));

                var placed = await Task.Run(
                    () => aligner.AlignAll(prefix, eligible, cancellationToken), cancellationToken)
                    .ConfigureAwait(true);

                cancellationToken.ThrowIfCancellationRequested();

                if (_scores is not null && !_streamingText)
                {
                    // The text is complete and the scan finished; the full preview owns it now.
                    // Checked on the window's thread, where the flag is cleared, so no publish
                    // below can land after the preview's.
                    break;
                }

                if (placed.All(words => words is null))
                {
                    // A refused pass places nothing. Keeping the previous head is strictly
                    // better than wiping it; the next stride, or the full preview, tries
                    // again with more scan behind it.
                    frontierUsed = frontier;
                    continue;
                }

                var timed = new List<TranscriptSegment>(eligible.Count);

                lock (_alignedGate)
                {
                    _alignedFor.Clear();

                    for (var i = 0; i < eligible.Count; i++)
                    {
                        if (placed[i] is not { Count: > 0 } words
                            || words.Where(w => w.EndSeconds > w.StartSeconds).ToList()
                                is not { Count: > 0 } sounded)
                        {
                            timed.Add(eligible[i]);
                            continue;
                        }

                        var moved = eligible[i] with
                        {
                            StartSeconds = sounded[0].StartSeconds,
                            EndSeconds = Math.Max(sounded[^1].EndSeconds, sounded[0].StartSeconds),
                        };

                        _alignedFor[moved] = words;
                        timed.Add(moved);
                    }
                }

                _timedHead = timed;
                _timedHeadCovers = eligible.Count;

                PublishInterim([.. timed, .. raws.Skip(eligible.Count)]);

                timedThrough = timed[^1].EndSeconds;
                frontierUsed = frontier;
                UsableThroughSeconds = timedThrough;
            }
        }
        catch (OperationCanceledException)
        {
            // The run was cancelled or superseded; whoever did that owns the transcript now.
        }
        catch (Exception exception)
        {
            // Progressive timing is a convenience over the streamed text; losing it costs
            // nothing the final pass does not restore.
            LogError(exception);
        }
    }

    private async Task ScanForWordsAsync(
        PcmAudio audio,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        using var step = RunningStep(CleanupStep);
        progress = new StepProgress(this, CleanupStep, progress);

        if (ForcedAligner.Find(_modelRoot) is not { } directory)
        {
            return;
        }

        ForgetAlignment("a new scan is starting");
        _scanStartedThisRun = true;

        using var working = Working(ModelRoles.Words);

        try
        {
            await Task.Run(() =>
            {
                var aligner = OpenAligner(directory, audio);

                while (true)
                {
                    try
                    {
                        // Handed over before the scan rather than after, so the progressive pass
                        // can place words against the growing grid. Placing needs no model — it
                        // is a Viterbi walk over scores already written — so it never contends
                        // with the scan for the session.
                        _aligner = aligner;

                        _scores = aligner.Scan(
                            audio,
                            progress,
                            cancellationToken,
                            (grid, seconds) =>
                            {
                                lock (_frontierGate)
                                {
                                    _scanPartial = grid;
                                    _scanFrontierSeconds = seconds;
                                }
                            },
                            aligner.OnNpu ? seconds => WaitForTextNear(seconds, cancellationToken) : null);

                        // The model goes the moment the scan ends: everything after — placing
                        // words, reading a stretch back, the duplicate-line trials — works from
                        // the scores alone. Held, it was ONNX Runtime's fp32 repack of the weights
                        // (1.1 GB) plus a working arena that grows and never shrinks (1.6 GB):
                        // 2.7 GB parked on a 16 GB machine, measured by
                        // malloc_history on a seven-minute file. On the NPU it is the compiled
                        // graph's context, and the NPU is Whisper's the rest of the time.
                        aligner.ReleaseModel();
                        Stage($"word scan ended ({aligner.Device})");
                        return;
                    }
                    catch (Exception exception) when (aligner.Accelerated && exception is not OperationCanceledException)
                    {
                        // An accelerator that fails mid-scan costs the time already spent, not
                        // the word times: the CPU starts over from the beginning.
                        LogError(exception);
                        Stage($"word scan: the {aligner.Device} failed, scanning on the CPU");
                        _aligner = null;
                        aligner.Dispose();

                        lock (_frontierGate)
                        {
                            _scanPartial = null;
                            _scanFrontierSeconds = 0;
                        }

                        aligner = ForcedAligner.Load(directory, _plan);
                    }
                    catch
                    {
                        _aligner = null;
                        aligner.Dispose();
                        throw;
                    }
                }
            }, cancellationToken).ConfigureAwait(true);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception exception)
        {
            // The estimate is still there, so this is a loss of precision rather than of the
            // transcript. The stack is kept: a whole recording quietly falling back to
            // estimates presents as sync drift, and the status line alone was missable.
            Status = $"Transcribed, but the words could not be timed exactly: {exception.Message}";
            LogError(exception);
        }
    }

    /// <summary>
    /// How far the NPU scan may run ahead of the streamed text before it waits.
    /// <para>
    /// The NPU runs one graph at a time, and the scan's windows queue back to back: left to
    /// itself, on the podcast it took the NPU for its whole minute and Whisper wrote nothing
    /// until it was done. Holding the scan this close to the text hands the NPU back after
    /// every few windows. Far enough ahead that each streamed window is already scanned past
    /// the progressive pass's margin when it lands, so it is clickable at once.
    /// </para>
    /// </summary>
    private const double NpuScanLeadSeconds = ProgressiveMarginSeconds + 15;

    /// <summary>Blocks the NPU scan while it is too far ahead of the text; see <see cref="NpuScanLeadSeconds"/>.</summary>
    private void WaitForTextNear(double seconds, CancellationToken cancellationToken)
    {
        while (_streamingText && !cancellationToken.IsCancellationRequested)
        {
            var written = _rawSoFar is { Count: > 0 } raws ? raws[^1].EndSeconds : 0;
            if (seconds <= written + NpuScanLeadSeconds)
            {
                return;
            }

            cancellationToken.WaitHandle.WaitOne(TimeSpan.FromMilliseconds(100));
        }
    }

    /// <summary>
    /// The aligner for this recording: on the GPU where DirectML takes it, else on the NPU beside
    /// Whisper once it has been compiled for it, else on the CPU.
    /// <para>
    /// The NPU is shared, and sharing it was measured on the podcast: Whisper alone 48 s and
    /// beside the scan 93 s, the scan alone 58 s and beside Whisper 81 s — against about 110 s
    /// for the 4-bit scan on two CPU threads, which also contended with the speaker model for
    /// cores. On the GPU, through Windows ML in this same process, the scan took 22–26 s and
    /// Whisper's decoder steps beside it were no slower than alone, so the GPU comes first and
    /// the NPU is the fallback. Shorter than one 14 s window, there is nothing to share, and the
    /// CPU is quicker than opening a session for it.
    /// </para>
    /// </summary>
    private ForcedAligner OpenAligner(string directory, PcmAudio audio)
    {
        if (_plan is { } gpuPlan
            && GpuAligner.Applies
            && GpuAligner.IsReady(directory)
            && audio.DurationSeconds >= GpuAligner.ShortestSeconds)
        {
            try
            {
                var gpu = ForcedAligner.LoadGpu(directory, gpuPlan);
                Stage("word scan on the GPU");
                return gpu;
            }
            catch (Exception exception)
            {
                // Opened before and refused now: a macOS or driver update can change what the
                // GPU accepts. Thrown away so the next launch prepares it again.
                LogError(exception);
                Stage("word scan: the GPU refused the aligner; forgetting it");
                GpuAligner.Forget(directory);
            }
        }

        if (_plan is { } plan
            && NpuAligner.Applies(plan)
            && NpuAligner.IsReady(directory)
            && audio.DurationSeconds >= NpuAligner.ShortestSeconds)
        {
            try
            {
                var npu = ForcedAligner.LoadNpu(directory, plan);
                Stage("word scan on the NPU");
                return npu;
            }
            catch (Exception exception)
            {
                // Opened before and refused now: a driver update can do that to a compiled
                // graph. Thrown away so the next launch compiles one this driver accepts.
                LogError(exception);
                Stage("word scan: the NPU refused the compiled aligner; forgetting it");
                NpuAligner.Forget(directory);
            }
        }

        return ForcedAligner.Load(directory, _plan);
    }

    /// <summary>The one compile per session; a second initialisation must not start another over it.</summary>
    private Task? _npuAlignerPreparing;

    private Task? _gpuAlignerPreparing;

    /// <summary>
    /// Readies the word aligner for the GPU, once per machine, in the background. On the Mac a
    /// rewrite and compile, a minute or so; on Windows only proving DirectML opens it. Either way
    /// a 630 MB download first where only the 4-bit build is installed. Nothing waits on it;
    /// scans stay on the CPU until it is done.
    /// </summary>
    private async Task PrepareGpuAlignerAsync()
    {
        if (!GpuAligner.Applies
            || _plan is not { } plan
            || ForcedAligner.Find(_modelRoot) is not { } directory
            || GpuAligner.IsReady(directory))
        {
            return;
        }

        try
        {
            Stage("GPU aligner: preparing");

            if (await GpuAligner.PrepareAsync(directory, plan, message => Stage($"GPU aligner: {message}")).ConfigureAwait(true))
            {
                Raise(nameof(HardwareSummary));
            }
        }
        catch (Exception exception)
        {
            // Optional: the CPU scan is what every run used before, and it still works.
            LogError(exception);
            Stage($"GPU aligner: not prepared ({exception.Message})");
        }
    }

    /// <summary>
    /// Compiles the word aligner for the NPU, once per machine, in the background.
    /// <para>
    /// Four to five minutes and about 8 GB at its peak, so only where memory is not tight, and
    /// never in anyone's way: nothing waits on it, it runs at the lowest priority, and scans
    /// stay on the CPU until it is done. A compile cut short leaves nothing behind and starts
    /// over next launch.
    /// </para>
    /// </summary>
    private async Task PrepareNpuAlignerAsync()
    {
        // Where the GPU scans, the NPU aligner would be eight minutes of compile for a fallback.
        if (_plan is not { } plan
            || GpuAligner.Applies
            || !NpuAligner.Applies(plan)
            || MemoryIsTight
            || ForcedAligner.Find(_modelRoot) is not { } directory
            || NpuAligner.IsReady(directory))
        {
            return;
        }

        try
        {
            Stage("NPU aligner: preparing");

            if (await NpuAligner.PrepareAsync(directory, plan, message => Stage($"NPU aligner: {message}")).ConfigureAwait(true))
            {
                // The chip names the aligner by where it runs, read from disk when it renders.
                Raise(nameof(HardwareSummary));
            }
        }
        catch (Exception exception)
        {
            // Optional: the CPU scan is what every run used before, and it still works.
            LogError(exception);
            Stage($"NPU aligner: not compiled ({exception.Message})");
        }
    }

    /// <summary>
    /// Places the words of the finished transcript onto the frames the scan produced.
    /// <para>
    /// Cheap, because the model has already run: this is a Viterbi pass over a few hundred frames
    /// per segment. Anything it cannot place keeps the estimate, so a failure costs precision on
    /// one segment and nothing else.
    /// </para>
    /// </summary>
    /// <param name="keepAligner">
    /// Holds on to the aligner object afterwards, for the final pass over the cleaned text.
    /// The model inside it is already gone — released when the scan ended, since placing
    /// words needs only the scores.
    /// </param>
    private async Task<IReadOnlyList<TimedSegment>> AlignWordsAsync(
        IReadOnlyList<TranscriptSegment> segments,
        IProgress<double>? progress,
        CancellationToken cancellationToken,
        bool keepAligner = false)
    {
        var untimed = () => (IReadOnlyList<TimedSegment>)
            [.. segments.Select(segment => new TimedSegment(segment, []))];

        _unheardTail = 0;

        if (_aligner is not { } aligner || _scores is not { } scores)
        {
            // Silent only on a machine that never had a scan: there, estimates are simply
            // what the app does. A run that HAD a scan arriving here is the sync-drift bug
            // wearing its quietest costume, and it gets a named stack instead of a shrug.
            if (_scanStartedThisRun)
            {
                Status = "Transcribed, but the word times were lost before placement; "
                    + "word times are estimates.";
                LogError(new InvalidOperationException(
                    $"Alignment state missing at placement: aligner={_aligner is not null}, "
                    + $"scores={_scores is not null}, last forgotten: {_alignmentForgottenBy ?? "never"}"));
            }

            return untimed();
        }

        RecordAlignmentInput(segments);

        var placed = new List<TimedSegment>(segments.Count);
        var unheard = 0;
        var doubled = 0;

        try
        {
            await Task.Run(() =>
            {
                var limit = scores.SecondsAt(scores.Frames);

                // The whole transcript in one pass, so text order and time order are jointly
                // monotonic by construction. Per-segment windows were tried in every shape a
                // window has and each failed somewhere; the pass makes those failures
                // unrepresentable rather than tuned against.
                var all = aligner.AlignAll(scores, segments, cancellationToken);

                // A segment stamped past the end of the recording is almost always real speech
                // whose stamps the final padded window inflated — reading the last seconds of
                // one such recording back proved an outro convicted as invented was spoken,
                // word for word. The global pass places inflated stamps correctly on its own,
                // so this is only a safety net for text that truly has no audio, and conviction
                // demands both failures at once: words that neither occupy a plausible share of
                // the time the text needs nor read as themselves where they landed. Dropping
                // real speech is the worse lie, and this trial has told it once already.
                var dropped = new bool[segments.Count];

                for (var i = 0; i < segments.Count; i++)
                {
                    if (segments[i].StartSeconds < limit)
                    {
                        continue;
                    }

                    var claimed = Math.Max(
                        1.0, segments[i].EndSeconds - segments[i].StartSeconds);

                    var proof = all[i]?.Where(w => w.EndSeconds > w.StartSeconds).ToList();

                    var span = proof is { Count: > 0 }
                        ? proof[^1].EndSeconds - proof[0].StartSeconds
                        : 0;

                    var heard = proof is { Count: > 0 }
                        ? aligner.Read(scores, proof[0].StartSeconds, proof[^1].EndSeconds)
                        : string.Empty;

                    if (span < claimed * 0.3
                        && TextLikeness.Share(segments[i].Text, heard) < 0.45)
                    {
                        dropped[i] = true;
                        unheard++;
                    }
                }

                // Once judged, the pass runs again without the condemned lines. Under a global
                // path the invented tokens do not just cram — the path has to reserve real
                // frames for them, squeezing the words that actually own that audio, and one
                // invented line can even fake a passing grade with the room another's tokens
                // freed up. Dropping them and realigning returns the audio to its owners. The
                // pass costs well under a second, so a second one is free.
                if (unheard > 0)
                {
                    Repass();
                }

                // A line the transcriber wrote twice is the one failure the global pass cannot
                // absorb. Trimming catches the copies it can see at a seam, but a copy landing
                // a few words inside a segment survives it — and under a single monotone path a
                // surviving twin is no longer cosmetic: every letter of it must be funded with
                // real frames, so the path parks the copy on top of whatever is actually said
                // there and shoves the sentences around it seconds off. On one podcast a
                // duplicated "They cannot be victims to this." put the marker a few words
                // behind where the copy sat and a sentence or two behind by the end.
                //
                // Conviction takes two proofs, because reading badly alone is how mumbled and
                // crosstalked lines read too. The text must be a verbatim copy of a neighbour's
                // — folded, so hyphens and case cannot hide it — and the audio under its
                // placement must not read as it. One conviction per round, then the pass runs
                // again: a real line merely displaced by the twin is re-placed, not condemned
                // with it.
                for (var round = 0; round < 3; round++)
                {
                    var worst = -1;
                    // The bar is "reads as itself", not "reads as nothing". A twin parked on its
                    // neighbour's sentence still shares letters with it by coincidence — LCS is
                    // generous over short strings — and 0.35 let this one pass. A real verbatim
                    // repeat sits on its own audio and clears 0.5 easily.
                    var worstShare = 0.5;

                    for (var i = 0; i < segments.Count; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();

                        if (dropped[i])
                        {
                            continue;
                        }

                        var own = TextLikeness.Fold(segments[i].Text);

                        if (own.Length < 12 || !CopiedNearby(i, own))
                        {
                            continue;
                        }

                        var proof = all[i]?.Where(w => w.EndSeconds > w.StartSeconds).ToList();

                        if (proof is not { Count: > 0 })
                        {
                            continue;
                        }

                        var heard = aligner.Read(
                            scores, proof[0].StartSeconds, proof[^1].EndSeconds);
                        var asItself = TextLikeness.Share(segments[i].Text, heard);

                        if (asItself < worstShare)
                        {
                            worstShare = asItself;
                            worst = i;
                        }
                    }

                    if (worst < 0)
                    {
                        break;
                    }

                    dropped[worst] = true;
                    doubled++;
                    Repass();
                }

                progress?.Report(1);

                bool CopiedNearby(int i, string own)
                {
                    for (var n = Math.Max(0, i - 2); n <= Math.Min(segments.Count - 1, i + 2); n++)
                    {
                        if (n != i && TextLikeness.Fold(segments[n].Text).Contains(own, StringComparison.Ordinal))
                        {
                            return true;
                        }
                    }

                    return false;
                }

                void Repass()
                {
                    var survivors = new List<TranscriptSegment>(segments.Count);
                    var back = new List<int>(segments.Count);

                    for (var i = 0; i < segments.Count; i++)
                    {
                        if (!dropped[i])
                        {
                            survivors.Add(segments[i]);
                            back.Add(i);
                        }
                    }

                    var again = aligner.AlignAll(scores, survivors, cancellationToken);
                    var remapped = new IReadOnlyList<WordTimings.Word>?[segments.Count];

                    for (var k = 0; k < back.Count; k++)
                    {
                        remapped[back[k]] = again[k];
                    }

                    all = remapped;
                }

                for (var i = 0; i < segments.Count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();

                    if (dropped[i])
                    {
                        continue;
                    }

                    var words = all[i];

                    if (words is null)
                    {
                        placed.Add(new TimedSegment(segments[i], []));
                        continue;
                    }

                    var sounded = words.Where(w => w.EndSeconds > w.StartSeconds).ToList();

                    var moved = sounded.Count > 0
                        ? segments[i] with
                        {
                            StartSeconds = sounded[0].StartSeconds,
                            EndSeconds = Math.Max(sounded[^1].EndSeconds, sounded[0].StartSeconds),
                        }
                        : segments[i];

                    placed.Add(new TimedSegment(moved, words));
                }
            }, cancellationToken).ConfigureAwait(true);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception exception)
        {
            Status = $"Transcribed, but the words could not be timed exactly: {exception.Message}";
            LogError(exception);
            return untimed();
        }
        finally
        {
            if (!keepAligner)
            {
                ReleaseAlignmentModel();
            }
        }

        _unheardTail = unheard;
        _doubledLines = doubled;

        if (placed.Count + unheard + doubled != segments.Count)
        {
            // Never silent: this books every word as an estimate, and an estimated transcript
            // presents as sync drift with nothing anywhere saying why.
            Status = $"Transcribed, but the word timings did not balance "
                + $"({placed.Count} placed, {unheard} unheard, {doubled} doubled of {segments.Count}); "
                + "word times are estimates.";
            LogError(new InvalidOperationException(
                $"Alignment count mismatch: {placed.Count}+{unheard}+{doubled} != {segments.Count}"));
            return untimed();
        }

        return placed;
    }

    /// <summary>
    /// Writes down what aligning and attribution did to the segment boundaries.
    /// <para>
    /// A file rather than the status line: it is a page of numbers nobody wants during a
    /// transcription, and it needs to survive the run to be read afterwards.
    /// </para>
    /// </summary>
    private void Record(IReadOnlyList<TranscriptSegment> before, IReadOnlyList<TimedSegment> after)
    {
        try
        {
            var report = AlignmentCrowding.Describe(before, after);

            File.WriteAllText(
                CrowdingReportPath,
                AlignmentCrowding.Format(report, SourceName));

            if (report.OverlappedAfter > report.OverlappedBefore)
            {
                Status = $"Transcribed. {report.OverlappedAfter} of {Math.Max(1, report.Segments - 1)} "
                    + $"segment boundaries overlap — see {Path.GetFileName(CrowdingReportPath)}.";
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // A diagnostic that cannot be written is not worth failing a transcription over.
        }
    }

    /// <summary>Where the crowding report is written.</summary>
    public static string CrowdingReportPath { get; } =
        Path.Combine(Path.GetTempPath(), "localscribe-alignment.txt");

    /// <summary>
    /// Trailing lines dropped because the recording ends before they are spoken.
    /// </summary>
    private int _unheardTail;

    /// <summary>Lines dropped because the transcriber wrote them twice.</summary>
    private int _doubledLines;

    /// <summary>
    /// Writes the aligner's exact input — the transcriber's stamps as the corridor will anchor
    /// on them. The app's placements and the checker's diverge on the same audio, and the one
    /// input the checker cannot reproduce is these stamps: a saved archive's bounds have been
    /// through an alignment already. This makes the app's run repeatable outside the app.
    /// </summary>
    private static void RecordAlignmentInput(IReadOnlyList<TranscriptSegment> segments)
    {
        try
        {
            var text = new StringBuilder();

            foreach (var segment in segments)
            {
                text.AppendLine(FormattableString.Invariant(
                    $"{segment.StartSeconds:F2}\t{segment.EndSeconds:F2}\t{segment.Text}"));
            }

            File.WriteAllText(
                Path.Combine(Path.GetTempPath(), "localscribe-input.txt"), text.ToString());
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // A diagnostic that cannot be written is not worth failing the transcript over.
        }
    }

    /// <summary>What "finished" should say, given what had to be left out along the way.</summary>
    private string DoneStatus()
    {
        var text = RunTimes.Describe(
            RunSeconds,
            _audio?.DurationSeconds ?? 0,
            ProgressSteps.Select(step => (step.Label, step.TookSeconds)));

        if (_unheardTail > 0)
        {
            text += $" The recording ends before its last {_unheardTail} line(s) are spoken, "
                + "so they were left out.";
        }

        if (_doubledLines > 0)
        {
            text += $" {_doubledLines} line(s) the transcriber wrote twice were dropped.";
        }

        lock (_correctionsGate)
        {
            var places = _spelled.Sum(fix => WordCorrections.Occurrences(fix.Wrong, _segments));

            if (places > 0)
            {
                text += places == 1
                    ? " 1 name was corrected from your list."
                    : $" {places} names were corrected from your list.";
            }

            Stage($"names from the list: {places} corrected, {_spellingTime.TotalMilliseconds:F0} ms in all");
        }

        return text;
    }

    /// <summary>
    /// Lets go of the network but keeps what a second attempt would need.
    /// <para>
    /// Scanning the recording is most of the cost of timing words and depends only on the audio,
    /// so its result stays: about eight megabytes an hour, against a scan that takes roughly half
    /// the length of the recording to repeat.
    /// </para>
    /// </summary>
    private void ReleaseAlignmentModel() => _aligner?.ReleaseModel();



    /// <summary>Lets go of the scores as well, when there is no transcript they belong to.</summary>
    /// <summary>Who last forgot the alignment, and when — testimony for the early-out below.</summary>
    private string? _alignmentForgottenBy;

    /// <summary>True once this run started a scan, so losing it later is reportable.</summary>
    private bool _scanStartedThisRun;

    private void ForgetAlignment(string reason = "unrecorded")
    {
        _alignmentForgottenBy = $"{DateTime.Now:HH:mm:ss} {reason}";
        _aligner?.Dispose();
        _aligner = null;
        _scores = null;
    }

    /// <summary>
    /// A scan started beside transcription, waiting for the finish stages to collect it.
    /// Nulled where it is consumed; a failed transcription leaves it to finish on its own —
    /// ScanForWordsAsync reports its own failures, and the next run's scan forgets its state.
    /// </summary>
    private Task? _scanInFlight;

    /// <summary>Where the early scan has got to, and who wants to hear about it next.</summary>
    private double _scanFraction;
    private Action<double>? _scanProgressTarget;

    /// <summary>
    /// Speaker finding started beside transcription, collected by the finish stages the way
    /// the early scan is. Already wrapped to put its answer on screen the moment it lands —
    /// mid-stream if it beats the transcriber, labelling each window as it arrives.
    /// </summary>
    private Task<IReadOnlyList<SpeakerTurn>?>? _turnsInFlight;

    private double _turnsFraction;
    private Action<double>? _turnsProgressTarget;

    /// <summary>
    /// Whether speaker finding starts when the audio loads rather than when transcription
    /// ends. Measured on the Mac (see <see cref="ScanAfterTranscription"/>), and since on the
    /// Snapdragon, where it shares the CPU with the scan beside a transcriber on the NPU.
    /// <para>
    /// On the podcast at Balanced, seconds from the start of transcription to labels on
    /// screen: 68, 68, 67 when speakers waited for transcription, 40, 32, 32, 32 when they
    /// started with the audio — with the first clickable words no later (33–41 against
    /// 32–40) and the run done no later either. Nemotron takes about ten seconds of two
    /// threads for seven minutes of audio, which the scan beside it does not notice. Labels
    /// still arrive only where the scan has timed the words, because the Windows transcriber
    /// hears none of its own; they arrive with the first timed lines instead of after the
    /// last transcribed one. The pyannote pipeline, heavier and unmeasured in this position,
    /// keeps the old order. LOCALSCRIBE_DIARIZE_EARLY=1 or 0 overrides.
    /// </para>
    /// </summary>
    private static bool DiarizeEarly => Environment.GetEnvironmentVariable("LOCALSCRIBE_DIARIZE_EARLY") switch
    {
        "1" => true,
        "0" => false,
        _ => OperatingSystem.IsMacOS() || SpeakerEngines.Current == SpeakerEngine.Sortformer,
    };

    /// <summary>The alignment model, held only between the scan and the placing.</summary>
    private ForcedAligner? _aligner;

    /// <summary>What the model made of the recording, frame by frame.</summary>
    private AlignmentScores? _scores;

    /// <summary>The transcript in one of the formats the save dialog offers.</summary>
    public string Export(TranscriptFormat format) => format switch
    {
        TranscriptFormat.Markdown => TranscriptFormatter.ToMarkdown(Paragraphs, SourceName),
        TranscriptFormat.SubRip => TranscriptFormatter.ToSubRip(_corrected.Shown),
        _ => TranscriptFormatter.ToPlainText(Paragraphs),
    };

    /// <summary>
    /// Works out who spoke when, if the speaker models are installed.
    /// <para>
    /// Optional on purpose. Whisper does not separate voices and the models that do are a
    /// separate download, so a machine without them transcribes exactly as before rather than
    /// failing. A failure here costs the labels, not the transcript.
    /// </para>
    /// </summary>
    private async Task<IReadOnlyList<TranscriptSegment>> AttributeSpeakersAsync(
        IReadOnlyList<TranscriptSegment> segments,
        PcmAudio audio,
        int? speakers = null)
    {
        Status = "Working out who spoke…";
        Progress = 0;

        var found = new Progress<double>(fraction =>
        {
            Progress = fraction;
            Status = $"Working out who spoke… {(int)(fraction * 100)}%";
        });

        var turns = await FindTurnsAsync(audio, speakers, found).ConfigureAwait(true);

        if (turns is null)
        {
            return segments;
        }

        _lastTurns = turns;

        // Timed again first, because this runs over the segments as they were before speakers
        // were attached and the words held now belong to the pieces they were divided into. The
        // scan is kept, so this is the cheap half of alignment rather than a second pass over
        // the audio.
        var timed = await AlignWordsAsync(segments, found, _cancellation?.Token ?? default)
            .ConfigureAwait(true);

        return Attribute(timed, turns);
    }

    /// <summary>
    /// Works out who spoke when, from the audio alone. Null when the models are missing or the
    /// run failed.
    /// <para>
    /// Separated from attribution because the two have completely different dependencies, and
    /// keeping them together hid that. Finding the turns needs the recording and nothing else —
    /// not the words, not their timings. Attaching those turns to segments is pure bookkeeping
    /// and costs nothing once both have finished.
    /// </para>
    /// </summary>
    private async Task<IReadOnlyList<SpeakerTurn>?> FindTurnsAsync(
        PcmAudio audio,
        int? speakers,
        IProgress<double>? progress)
    {
        using var working = Working(ModelRoles.Speakers);
        using var step = RunningStep(WhoSaidWhatStep);
        progress = new StepProgress(this, WhoSaidWhatStep, progress);

        if (SpeakerEngines.Current == SpeakerEngine.Sortformer)
        {
            return await FindTurnsWithNemotronAsync(audio, speakers, progress).ConfigureAwait(true);
        }

        var directory = Path.Combine(_modelRoot, "diarization");

        if (!File.Exists(Path.Combine(directory, "segmentation.onnx")))
        {
            return null;
        }

        try
        {
            return await Task.Run(() =>
            {
                // Under the thread budget, which each platform adopted only after a --diarize
                // turn diff came back byte-identical (see SpeakerDiarizer.Load): the tuning is
                // frozen, and thread count can reorder float summation.
                using var diarizer = SpeakerDiarizer.Load(directory, _plan);

                // Speakers are followed through the audio rather than told apart by their
                // voices, whether or not a count was given. Two local speakers in one window
                // are two different people — the segmentation model reports that directly, and
                // it survives recordings the embedding model cannot read at all.
                //
                // With no count, the same facts put a floor under it: colouring the graph of
                // who talked over whom says how few people the evidence can be explained by.
                // On a phone-quality interview that finds three, where clustering voices found
                // nineteen with one of them holding 85% of the speech.
                //
                // Measured against the old path on everything to hand: identical on the two
                // samples — 52/48 against 51/49, and ten rapid turns alternating cleanly in
                // both — and the difference between a usable transcript and an unusable one on
                // the real recording.
                // Which of the two, as recorded beside the models. Neither wins everywhere:
                // tracking rescued a phone recording of an argument that clustering split into
                // nineteen speakers, and clustering found five voices in a studio podcast where
                // tracking found three and 22 turns in seven minutes.
                var method = DiarizationChoice.Read(
                    Path.Combine(_modelRoot, "diarization"));

                var found = method == DiarizationMethod.Voices
                    ? diarizer.Diarize(
                        audio,
                        maxSpeakers: speakers,
                        exactSpeakers: speakers,
                        progress: progress,
                        cancellationToken: _cancellation?.Token ?? default)
                    : diarizer.DiarizeByTracking(
                        audio,
                        maxSpeakers: speakers,
                        exactSpeakers: speakers,
                        progress: progress,
                        cancellationToken: _cancellation?.Token ?? default);

                // Both paths report crosstalk now: tracking measures it between windows, and
                // the voices path reads the segmentation model's own overlap classes — the
                // frames on which it heard two speakers at once.
                _overlaps = diarizer.LastOverlaps;

                return found;
            }).ConfigureAwait(true);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception exception)
        {
            Status = $"Transcribed, but speakers could not be identified: {exception.Message}";
            return null;
        }
    }

    /// <summary>
    /// Who spoke when, by Nemotron. Null when the model is missing or the run failed.
    /// <para>
    /// One model where the pipeline chains three, so there is nothing here to tune: no
    /// threshold, no choice between tracking and comparing voices. A speaker count from the
    /// user is met by folding the extras into whoever they sound most like, using the voice
    /// model the rename-by-voice feature already loads; Nemotron is never asked to split.
    /// </para>
    /// </summary>
    private async Task<IReadOnlyList<SpeakerTurn>?> FindTurnsWithNemotronAsync(
        PcmAudio audio,
        int? speakers,
        IProgress<double>? progress)
    {
        var directory = Path.Combine(_modelRoot, SortformerModelSource.DirectoryName);

        if (!SortformerModelSource.CanRun(directory))
        {
            return null;
        }

        var cancellation = _cancellation?.Token ?? default;

        try
        {
            return await Task.Run(() =>
            {
                using var diarizer = SortformerDiarizer.Load(
                    directory, _plan, SortformerModelSource.RunsFullPrecision(directory));

                var activity = diarizer.Diarize(audio, progress, cancellation);
                var turns = activity.Turns();

                // Read straight off the model: frames where two of its speakers are talking.
                _overlaps = activity.Overlaps();

                var heard = turns.Select(t => t.Speaker).Distinct().Count();
                var voices = Path.Combine(_modelRoot, "diarization");

                if (speakers is { } wanted && heard > wanted
                    && File.Exists(Path.Combine(voices, "embedding.onnx")))
                {
                    using var voiceModel = SpeakerDiarizer.Load(voices, _plan);
                    var prints = SortformerDiarizer.VoicePrints(voiceModel, audio, turns, cancellation);

                    turns = SpeakerMerging.ToCount(turns, prints, wanted);

                    // Recomputed, because two channels that are one person talking "over"
                    // each other is not crosstalk.
                    _overlaps = SpeakerMerging.Overlaps(turns);
                }
                else if (speakers is { } asked && heard < asked)
                {
                    _speakerShortfall = $"Only {heard} distinct voice{(heard == 1 ? " was" : "s were")} heard, not {asked}.";
                }

                return turns;
            }, cancellation).ConfigureAwait(true);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception exception)
        {
            Status = $"Transcribed, but speakers could not be identified: {exception.Message}";
            return null;
        }
    }

    /// <summary>Set when the user asked for more speakers than were heard, for the status line.</summary>
    private string? _speakerShortfall;

    /// <summary>How many distinct people the transcript is currently attributed to.</summary>
    public int SpeakerCount
    {
        get => _speakerCount;
        private set
        {
            if (_speakerCount == value)
            {
                return;
            }

            _speakerCount = value;
            Raise(nameof(SpeakerCount));
        }
    }

    // A named backing field rather than the `field` keyword, which the macOS build's compiler
    // does not speak yet: this file is compiled into both apps, so it holds to the older of
    // the two languages.
    private int _speakerCount;

    private static int DistinctSpeakers(IReadOnlyList<TranscriptSegment> segments) =>
        segments
            .Select(segment => segment.Speaker)
            .Where(speaker => !string.IsNullOrWhiteSpace(speaker))
            .Distinct(StringComparer.Ordinal)
            .Count();

    /// <summary>
    /// Whether to render speech as English rather than write it down as spoken.
    /// <para>
    /// Off, and it stays off unless asked. A transcript that quietly changes language is not a
    /// transcript of the recording — which is how this was found: a Portuguese recording came
    /// back in English because the language had been inherited from an earlier file, and that
    /// read as a feature nobody had chosen.
    /// </para>
    /// </summary>
    public bool TranslateToEnglish
    {
        get => _translateToEnglish;
        set
        {
            if (_translateToEnglish == value)
            {
                return;
            }

            _translateToEnglish = value;
            Raise(nameof(TranslateToEnglish));
        }
    }

    private bool _translateToEnglish;

    /// <summary>
    /// The language of the transcript on screen, or null when nothing has been transcribed.
    /// </summary>
    public string? SpokenLanguage
    {
        get => _spokenLanguage;
        private set
        {
            if (_spokenLanguage == value)
            {
                return;
            }

            _spokenLanguage = value;
            Raise(nameof(SpokenLanguage));
            Raise(nameof(CanOfferTranslation));
        }
    }

    private string? _spokenLanguage;

    /// <summary>
    /// True when rendering this recording in English would change anything.
    /// <para>
    /// English speech is the case where the offer is noise, and no detected language at all is
    /// the case where it would be a guess. Both hide it.
    /// </para>
    /// </summary>
    public bool CanOfferTranslation =>
        _sourcePaths is { Count: > 0 }
        && SpokenLanguage is { Length: > 0 } language
        && !language.Equals("en", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// What to ask the transcriber for.
    /// <para>
    /// Not named Task. A member called that shadows <see cref="System.Threading.Tasks.Task"/>
    /// throughout the class, and every <c>Task.Run</c> in the file stops compiling.
    /// </para>
    /// </summary>
    private SpeechTask RequestedTask =>
        TranslateToEnglish ? SpeechTask.TranslateToEnglish : SpeechTask.Transcribe;

    /// <summary>Where people talked over each other, from the last run.</summary>
    private IReadOnlyList<(double Start, double End)> _overlaps = [];

    /// <summary>The transcript as it came from the recogniser, before anything was done to it.</summary>
    private IReadOnlyList<TranscriptSegment> _rawSegments = [];

    /// <summary>Who spoke when, from the last run. Depends on the audio alone, so a retry keeps it.</summary>
    private IReadOnlyList<SpeakerTurn>? _lastTurns;

    /// <summary>
    /// Attaches speakers, cutting segments at the word the voice changed on where the words were
    /// measured and at a sentence end where they were not.
    /// <para>
    /// The sentence rule stays for the machine with no aligner installed, and keeps its repair
    /// for a speaker change that lands mid-sentence — which, without word times, is far more
    /// often a wrong turn than a real interruption. With word times the cut is evidence rather
    /// than a guess, so it is left alone.
    /// </para>
    /// </summary>
    private IReadOnlyList<TranscriptSegment> Attribute(
        IReadOnlyList<TimedSegment> timed,
        IReadOnlyList<SpeakerTurn> turns)
    {
        if (timed.Any(t => t.Words.Count > 0))
        {
            var pieces = WordLevelAttribution.Apply(timed, turns);

            // Before the aligned-times table is keyed, because the mark rewrites the segment
            // records and the table is keyed by value — marking afterwards would quietly hand
            // every crosstalk paragraph a loudness estimate instead of its measured words.
            pieces = CrosstalkMarks.Apply(pieces, _overlaps);

            // Renumbering rewrites the records too, so it obeys the same law: before the
            // table is keyed. Cluster order is not speaking order, and a transcript that
            // opens with "Speaker 2" reads as a bug even when the separation is right.
            var byVoice = pieces.Select(p => p.Segment).ToList();
            IReadOnlyList<TranscriptSegment> relabelled;

            // Names given while the run was still going are put back here, before keying, by
            // the same law as the renumbering.
            lock (_interimGate)
            {
                relabelled = _names.Apply(byVoice, SpeakerLabels.RenumberByAppearance(byVoice));
            }

            pieces = [.. pieces.Select((p, i) => p with { Segment = relabelled[i] })];

            // Here rather than after aligning. Aligning is not the last thing that moves a
            // boundary — dividing segments between speakers sets new ones from the words, and
            // the tidying that stops two segments claiming the same moment runs after that. A
            // report taken before either could not see whether they worked, and did not: it came
            // back byte-identical across a build that changed both.
            Record([.. timed.Select(t => t.Segment)], pieces);

            lock (_alignedGate)
            {
                _alignedFor.Clear();

                foreach (var piece in pieces.Where(p => p.Words.Count > 0))
                {
                    _alignedFor[piece.Segment] = piece.Words;
                }
            }

            return [.. pieces.Select(p => p.Segment)];
        }

        var attributed = SpeakerDiarizer.Attribute([.. timed.Select(t => t.Segment)], turns);

        // No measured words on this path, so the bounds-based mark is the honest one.
        var voiced = SpeakerAttribution.MarkOverlaps(
            SpeakerAttribution.KeepSentencesWhole(attributed), _overlaps);

        lock (_interimGate)
        {
            return _names.Apply(voiced, SpeakerLabels.RenumberByAppearance(voiced));
        }
    }

    /// <summary>True when there is audio to work out speakers from.</summary>
    public bool CanFindSpeakers => _audio is not null && _segmentsBeforeSpeakers.Count > 0;

    /// <summary>
    /// Works out the speakers again, told how many there are.
    /// <para>
    /// The count is the one thing a person always knows and the algorithm never does. Without it
    /// the number of speakers has to be inferred from a distance threshold, and a threshold that
    /// is slightly wrong for a recording fails in both directions at once — merging two people
    /// who sound alike while splitting one who moved closer to the microphone. Being told there
    /// are three removes the guess entirely.
    /// </para>
    /// </summary>
    /// <param name="speakers">How many people are talking, or null to infer it.</param>
    public async Task FindSpeakersAsync(int? speakers)
    {
        if (_audio is not { } audio || _segmentsBeforeSpeakers.Count == 0)
        {
            return;
        }

        Status = speakers is { } n ? $"Finding {n} speakers…" : $"{WhoSaidWhatLabel}…";
        _speakerShortfall = null;

        // A fresh search finds fresh voices; names kept against the old ones would land on
        // whoever the new labels happen to share a key with.
        ForgetNames();

        IsBusy = true;
        BeginSteps(ProgressStepState.Done, ProgressStepState.Done);

        IReadOnlyList<TranscriptSegment> attributed;

        try
        {
            attributed = await AttributeSpeakersAsync(_segmentsBeforeSpeakers, audio, speakers);
        }
        catch (OperationCanceledException)
        {
            Status = "Stopped.";
            return;
        }
        catch (Exception exception)
        {
            // Escaping here would take the whole app down with it — this runs from a click.
            Status = $"Could not work out the speakers: {exception.Message}";
            LogError(exception);
            return;
        }
        finally
        {
            EndSteps();
            IsBusy = false;
            Progress = 0;
        }

        SetTranscript(attributed);

        Status = SpeakerCount switch
        {
            0 => "No speakers were found.",
            1 => "Found one speaker.",
            var many => $"Found {many} speakers.",
        };

        // Said rather than hidden: the user named a number and is owed the reason it was not met.
        if (_speakerShortfall is { } shortfall)
        {
            Status = $"{Status} {shortfall}";
            _speakerShortfall = null;
        }
    }

    /// <summary>
    /// Renames a speaker, either for one paragraph or throughout.
    /// <para>
    /// Both are needed and they are not the same operation. Diarization splits one person into
    /// two often enough that "this part is also Kim" has to be possible, and having named
    /// someone once, naming every other thing they said has to be one action rather than
    /// thirty.
    /// </para>
    /// </summary>
    /// <param name="startSeconds">Start of the paragraph being renamed.</param>
    /// <param name="endSeconds">End of the paragraph being renamed.</param>
    /// <param name="currentName">The label as it stands, used to find the rest of them.</param>
    /// <param name="newName">What to call them.</param>
    /// <param name="everywhere">True to rename every paragraph currently sharing the label.</param>
    public void RenameSpeaker(
        double startSeconds,
        double endSeconds,
        string? currentName,
        string newName,
        bool everywhere)
    {
        if (string.IsNullOrWhiteSpace(newName) || _segments.Count == 0)
        {
            return;
        }

        var name = newName.Trim();

        // Kept as well as written, so the name survives every rebuild still to come: the
        // windows not yet transcribed, the scan's re-division, and the final assembly.
        lock (_interimGate)
        {
            var kept = !everywhere || _names.NameVoice(currentName ?? string.Empty, name);

            if (!everywhere)
            {
                _names.NamePart(startSeconds, endSeconds, name);
            }

            if (kept && _interimTurns is { } turns && _interimBase.Count > 0)
            {
                // Mid-run, the next publish rebuilds from the base anyway; relabelling from it
                // now is the same answer that publish will give, not a second opinion.
                SetTranscript(WithInterimSpeakers(_interimBase, turns));
                return;
            }
        }

        var updated = _segments.Select(segment =>
        {
            var inScope = everywhere
                ? string.Equals(segment.Speaker, currentName, StringComparison.Ordinal)

                // Otherwise only the segments inside the paragraph that was clicked. Compared on
                // midpoint so a segment straddling a boundary belongs to one paragraph rather
                // than to both or to neither.
                : Midpoint(segment) >= startSeconds && Midpoint(segment) <= endSeconds;

            return inScope ? segment with { Speaker = name } : segment;
        }).ToList();

        SetTranscript(updated);
        Status = everywhere ? $"Renamed to {name} throughout." : $"Renamed to {name} for that part.";
    }

    /// <summary>
    /// Renames one paragraph and every other one that sounds like the same person.
    /// <para>
    /// The answer to a merge, which renaming cannot fix on its own. "Rename everywhere" moves
    /// every paragraph carrying a label, which is right when two labels are one person and
    /// exactly wrong when one label is two: after peeling off the first paragraph by hand, the
    /// remaining label still means both people, so there is nothing left to point at. This
    /// takes the paragraph the user identified as an example and sorts the others against it by
    /// voice.
    /// </para>
    /// <para>
    /// It can decline. If the paragraphs do not divide into two voices, nothing is renamed
    /// beyond the one the user clicked, and the caller is told — a user can be wrong about a
    /// paragraph, and forcing a split on a single voice would scatter a correctly-labelled
    /// speaker across two names.
    /// </para>
    /// </summary>
    /// <returns>How many other paragraphs were moved, or -1 when there was no split to make.</returns>
    public async Task<int> RenameSpeakerByVoiceAsync(
        double startSeconds,
        double endSeconds,
        string? currentName,
        string newName)
    {
        // Not mid-run. Listening to the parts takes the busy state for itself and hands it
        // back when done — which, during a transcription, would declare the run finished while
        // it was still going. Renaming this part or every part is free and works throughout;
        // comparing voices waits for the finished transcript, as the windows say.
        if (string.IsNullOrWhiteSpace(newName) || _segments.Count == 0 || _audio is not { } audio || IsBusy)
        {
            return -1;
        }

        var directory = Path.Combine(_modelRoot, "diarization");
        if (!File.Exists(Path.Combine(directory, "embedding.onnx")))
        {
            return -1;
        }

        var name = newName.Trim();

        // The paragraph the user pointed at, and the others still carrying the old label.
        var example = Paragraphs.FirstOrDefault(paragraph =>
            paragraph.StartSeconds <= startSeconds && paragraph.EndSeconds >= endSeconds);

        if (example is null)
        {
            return -1;
        }

        var others = Paragraphs
            .Where(paragraph => !ReferenceEquals(paragraph, example))
            .Where(paragraph => string.Equals(paragraph.Speaker, currentName, StringComparison.Ordinal))
            .Where(paragraph => paragraph.EndSeconds - paragraph.StartSeconds >= ShortestComparableParagraph)
            .ToList();

        if (others.Count == 0)
        {
            RenameSpeaker(startSeconds, endSeconds, currentName, name, everywhere: false);
            return 0;
        }

        IsBusy = true;
        Status = "Listening to the other parts…";
        Progress = 0;

        SpeakerSplit.Result split;

        try
        {
            split = await Task.Run(() =>
            {
                // Under the thread budget, as every other model session is.
                using var diarizer = SpeakerDiarizer.Load(directory, _plan);

                if (diarizer.EmbedSpan(audio, example.StartSeconds, example.EndSeconds)
                    is not { } exampleVoice)
                {
                    return new SpeakerSplit.Result([], 0, false);
                }

                var voices = new List<float[]>(others.Count);
                var kept = new List<int>(others.Count);

                for (var i = 0; i < others.Count; i++)
                {
                    Progress = (i + 1) / (double)others.Count;

                    if (diarizer.EmbedSpan(audio, others[i].StartSeconds, others[i].EndSeconds)
                        is { } voice)
                    {
                        voices.Add(voice);
                        kept.Add(i);
                    }
                }

                var found = SpeakerSplit.ByExample(exampleVoice, voices);

                // Indexes come back against the embeddings that succeeded, which is a shorter
                // list than the paragraphs whenever one was too quiet to measure.
                return found with
                {
                    JoinsExample = found.JoinsExample.Select(index => kept[index]).ToList(),
                };
            }).ConfigureAwait(true);
        }
        catch (Exception exception)
        {
            Status = $"Could not compare the voices: {exception.Message}";
            return -1;
        }
        finally
        {
            IsBusy = false;
            Progress = 0;
        }

        if (!split.Split)
        {
            RenameSpeaker(startSeconds, endSeconds, currentName, name, everywhere: false);
            Status = $"Renamed that part to {name}. The other parts sound like the same voice, "
                + "so they were left alone.";
            return -1;
        }

        // Applied in one pass. Paragraphs are grouped by speaker, so renaming them one at a time
        // would regroup the transcript underneath the ranges still waiting to be renamed.
        var moving = split.JoinsExample.Select(index => others[index]).Append(example).ToList();

        var updated = _segments.Select(segment =>
        {
            var midpoint = Midpoint(segment);

            var inScope = moving.Any(paragraph =>
                midpoint >= paragraph.StartSeconds && midpoint <= paragraph.EndSeconds);

            return inScope ? segment with { Speaker = name } : segment;
        }).ToList();

        SetTranscript(updated);

        var moved = split.JoinsExample.Count;
        Status = moved == 0
            ? $"Renamed that part to {name}. No other part sounded like them."
            : $"Renamed that part and {moved} other{(moved == 1 ? "" : "s")} to {name}.";

        return moved;
    }

    /// <summary>
    /// Below this a paragraph identifies a voice too poorly to sort, so it keeps its label
    /// rather than being assigned on a guess.
    /// </summary>
    private const double ShortestComparableParagraph = 1.0;

    /// <summary>
    /// Everything that happens once the words exist: speakers and word timing, run side by side,
    /// then combined. Shared by both routes in, a file and a recording.
    /// </summary>
    /// <param name="spoken">The words as transcribed.</param>
    /// <param name="audio">The recording, or null when there is none to listen to again.</param>
    private async Task FinishTranscriptAsync(
        IReadOnlyList<TranscriptSegment> spoken,
        PcmAudio? audio,
        CancellationToken cancellationToken,
        double progressFloor = 0)
    {
        _rawSegments = spoken;

        if (audio is null)
        {
            _segmentsBeforeSpeakers = spoken;
            SetTranscript(spoken);
            return;
        }

        var stages = new SharedBar(this, progressFloor);

        // With the transcriber's own word times every line is clickable already; the stages
        // below refine it rather than unlock it, and the status line should say so.
        var speech = spoken.Where(segment => segment.Text.Any(char.IsLetterOrDigit)).ToList();

        if (speech.Count > 0 && speech.All(IsTimed))
        {
            stages.PreviewReady();
        }

        // The recording path publishes nothing interim before this, so what it shows is
        // the base the speakers will be attached to.
        lock (_interimGate)
        {
            if (_interimBase.Count == 0)
            {
                _interimBase = _segments;
            }
        }

        if (_turnsInFlight is { IsCompleted: false })
        {
            _turnsProgressTarget = stages.Speakers;
            stages.Speakers(_turnsFraction);
        }

        var listening = _turnsInFlight
            ?? ShowSpeakersWhenFoundAsync(FindTurnsAsync(audio, speakers: null, new Progress<double>(stages.Speakers)));

        _turnsInFlight = null;

        // A scan already started beside transcription is collected rather than restarted;
        // the recording path, which has no audio until the microphone stops, starts one here.
        // An early scan has been reporting into a relay since transcription began; the bar
        // adopts it here and hears where it already is. Without this the bar knew nothing of
        // the scan, called the run "Finishing… 100%", and sat there twenty-two minutes.
        if (_scanInFlight is { IsCompleted: false })
        {
            _scanProgressTarget = stages.Words;
            stages.Words(_scanFraction);
        }

        var scanning = _scanInFlight
            ?? ScanForWordsAsync(audio, new Progress<double>(stages.Words), cancellationToken);

        _scanInFlight = null;

        // The moment the scan lands, the raw transcript gets its word times and goes on screen —
        // clickable, playable, highlight following the voice. Placing words is the cheap half
        // of alignment once the scan exists; the final assembly replaces it in place.
        var previewing = PreviewTimedAsync(spoken, scanning, stages, cancellationToken);

        // Each lane says when it ends. A run whose final assembly never came had all four
        // lanes looking healthy from outside, and nothing could say which one never finished.
        Stage("finish stages started");
        _ = listening.ContinueWith(t => Stage($"speakers ended: {t.Status}"), TaskScheduler.Default);
        _ = scanning.ContinueWith(t => Stage($"scan ended: {t.Status}"), TaskScheduler.Default);
        _ = previewing.ContinueWith(t => Stage($"preview ended: {t.Status}"), TaskScheduler.Default);

        await Task.WhenAll(listening, scanning, previewing);

        Stage("all lanes ended; assembling");

        var turns = await listening;

        _lastTurns = turns;

        await AssembleAsync(spoken, stages, cancellationToken);
    }

    /// <summary>
    /// Passes the diarizer's answer through, putting it on screen the moment it lands rather
    /// than when the scan finishes.
    /// </summary>
    private async Task<IReadOnlyList<SpeakerTurn>?> ShowSpeakersWhenFoundAsync(
        Task<IReadOnlyList<SpeakerTurn>?> finding)
    {
        var turns = await finding.ConfigureAwait(true);

        // Shown whether or not the scan has finished. The final assembly ends the interim and
        // replaces all of this with the measured division.
        if (turns is { Count: > 0 })
        {
            ShowInterimSpeakers(turns);
        }

        return turns;
    }

    /// <summary>
    /// Puts the raw transcript on screen with its words timed, as soon as the scan allows.
    /// <para>
    /// A failure here costs only the preview — the final assembly neither knows nor cares —
    /// so nothing but a real cancellation is allowed out.
    /// </para>
    /// </summary>
    private async Task PreviewTimedAsync(
        IReadOnlyList<TranscriptSegment> spoken,
        Task scanning,
        SharedBar stages,
        CancellationToken cancellationToken)
    {
        try
        {
            await scanning.ConfigureAwait(true);

            if (_scores is null || spoken.Count == 0)
            {
                return;
            }

            var timed = await AlignWordsAsync(
                spoken, progress: null, cancellationToken, keepAligner: true).ConfigureAwait(true);

            cancellationToken.ThrowIfCancellationRequested();

            // The times table is keyed here the way Attribute keys it, because the window
            // looks words up by segment value; the final assembly clears and rekeys it.
            lock (_alignedGate)
            {
                _alignedFor.Clear();

                foreach (var piece in timed.Where(t => t.Words.Count > 0))
                {
                    _alignedFor[piece.Segment] = piece.Words;
                }
            }

            PublishInterim([.. timed.Select(t => t.Segment)]);
            UsableThroughSeconds = 0;
            stages.PreviewReady();
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception exception)
        {
            LogError(exception);
        }
    }

    /// <summary>
    /// Everything that follows from the text: repeats trimmed, speakers attached, words timed.
    /// </summary>
    private async Task AssembleAsync(
        IReadOnlyList<TranscriptSegment> cleaned,
        SharedBar stages,
        CancellationToken cancellationToken)
    {
        // Read across the segments, not just inside each one. The stitcher repairs what it can
        // see at the seam between two windows, but the two copies of a looped sentence usually
        // land in two different segments — the transcriber breaks where a sentence ends, which
        // is exactly between them. This is the last point before the reader.
        cleaned = RepeatedPhrase.TrimAcross(cleaned);

        // A segment with no letters or digits in it was never speech — the transcriber pads
        // music and silence with ellipses. It cannot be aligned, so it would keep its raw
        // stamp and land between neighbours placed by measurement, out of order: one such "…"
        // printed itself thirty seconds deep into the middle of a conversation. A reader
        // loses nothing a reader ever had.
        cleaned = [.. cleaned.Where(segment => segment.Text.Any(char.IsLetterOrDigit))];

        _segmentsBeforeSpeakers = cleaned;

        // Words first, then speakers. The other way round for a long time, and that was what
        // lost most of the diarization: a segment could only be cut where a sentence ended, so a
        // speaker change with no sentence end near it had nowhere to go and the whole segment
        // went to whoever held most of it. On the debate recording 26 of 31 changes fell inside
        // a segment. Measured word times give a boundary to cut on.
        var timed = _scores is not null
            ? await AlignWordsAsync(cleaned, new Progress<double>(stages.Words), cancellationToken)
            : [.. cleaned.Select(segment => new TimedSegment(segment, []))];

        // Crosstalk is marked inside Attribute, not here: marking rewrites the segment records,
        // and the aligned-times table Attribute builds is keyed by value — a record rewritten
        // after keying quietly trades its measured words for a loudness estimate.
        var finished = _lastTurns is null
            ? [.. timed.Select(t => t.Segment)]
            : Attribute(timed, _lastTurns);

        EndInterim();
        SetTranscript(finished);
        RecordSpans(finished);
    }

    /// <summary>
    /// One progress bar shared by the two stages after the raw transcript.
    /// <para>
    /// Time remaining rather than fraction done: the stages are parallel and wildly uneven, so
    /// the mean of their fractions leapt early and then crawled, which read as stuck. Each
    /// stage's own rate says how long its remainder needs; the slowest one is the wait; elapsed
    /// over elapsed-plus-remainder is the bar. Until every running stage has shown enough to be
    /// rated, the mean stands in.
    /// </para>
    /// </summary>
    private sealed class SharedBar(MainViewModel owner, double floor = 0)
    {
        private readonly object _gate = new();

        private double _speakers;
        private double _words;
        private bool _findingSpeakers;
        private bool _timingWords;
        private bool _usable;

        private readonly System.Diagnostics.Stopwatch _clock = System.Diagnostics.Stopwatch.StartNew();
        private double _speakersT0 = -1;
        private double _wordsT0 = -1;
        private double _shown;
        private double? _left;

        /// <summary>
        /// The timed preview is on screen: from here on, every progress line leads with the
        /// part the user can act on, so the rest reads as what it is — background work.
        /// </summary>
        public void PreviewReady()
        {
            lock (_gate)
            {
                _usable = true;
            }

            Publish();
        }

        public void Speakers(double fraction)
        {
            lock (_gate)
            {
                if (!_findingSpeakers)
                {
                    _speakersT0 = _clock.Elapsed.TotalSeconds;
                }

                _findingSpeakers = true;
                _speakers = fraction;
            }

            Publish();
        }

        public void Words(double fraction)
        {
            lock (_gate)
            {
                if (!_timingWords)
                {
                    _wordsT0 = _clock.Elapsed.TotalSeconds;
                }

                _timingWords = true;
                _words = fraction;
            }

            Publish();
        }

        private void Publish()
        {
            double fraction;
            double? overall = null;
            string what;

            lock (_gate)
            {
                var running = (_findingSpeakers ? 1 : 0) + (_timingWords ? 1 : 0);
                if (running == 0)
                {
                    return;
                }

                double Remaining(bool on, double f, double t0)
                {
                    if (!on || f >= 1)
                    {
                        return 0;
                    }

                    if (f < 0.02 || t0 < 0)
                    {
                        return double.NaN;
                    }

                    return (_clock.Elapsed.TotalSeconds - t0) * (1 - f) / f;
                }

                var remainders = new[]
                {
                    Remaining(_findingSpeakers, _speakers, _speakersT0),
                    Remaining(_timingWords, _words, _wordsT0),
                };

                var fractions = new[] { _speakers, _words };
                var worst = 0.0;
                var worstFraction = 1.0;
                var unrated = false;

                for (var i = 0; i < remainders.Length; i++)
                {
                    if (double.IsNaN(remainders[i]))
                    {
                        unrated = true;
                    }
                    else if (remainders[i] > worst)
                    {
                        worst = remainders[i];
                        worstFraction = fractions[i];
                    }
                }

                if (unrated)
                {
                    fraction = ((_findingSpeakers ? _speakers : 0) + (_timingWords ? _words : 0)) / running;
                }
                else
                {
                    // Two answers to two questions. The bar is the whole run — elapsed over
                    // elapsed-plus-remainder, which only ever grows. The number is the stage
                    // being waited on, in its own terms.
                    var elapsed = _clock.Elapsed.TotalSeconds;
                    overall = elapsed / Math.Max(0.001, elapsed + worst);
                    fraction = worstFraction;
                }

                _left = unrated || worst < 10 ? null : worst;

                // Named by what is STILL working, not what has ever worked: a stage that
                // finished in seconds must not headline the label for the rest of the run.
                what = (_findingSpeakers && _speakers < 1, _timingWords && _words < 1) switch
                {
                    (true, true) => $"{WhoSaidWhatLabel}, and {CleanupLabel.ToLowerInvariant()}",
                    (true, false) => WhoSaidWhatLabel,
                    (false, true) => CleanupLabel,
                    _ => "Finishing",
                };

                if (_usable)
                {
                    what = $"Transcript ready — click any line. {what}";
                }
                else if (owner.UsableThroughSeconds > 0)
                {
                    what = $"Clickable through {TranscriptFormatter.Clock(owner.UsableThroughSeconds)} "
                        + $"(grey still timing). {what}";
                }
            }

            // Mapped above the floor the earlier phase already earned, and never backwards:
            // the bar once jumped from full back to nearly empty when the finish stages began.
            _shown = Math.Max(_shown, floor + ((overall ?? fraction) * (1 - floor)));
            owner.Progress = _shown;
            owner.Status = _left is { } left
                ? $"{what}… {(int)(fraction * 100)}% — about {TranscriptFormatter.Clock(left)} left"
                : $"{what}… {(int)(fraction * 100)}%";
        }
    }

    private static double Midpoint(TranscriptSegment segment) =>
        segment.StartSeconds + ((segment.EndSeconds - segment.StartSeconds) / 2);

    /// <summary>Throws the transcript away and releases the audio behind it.</summary>
    public void Discard()
    {
        Player.Clear();

        _audio = null;
        _segmentsBeforeSpeakers = [];

        lock (_alignedGate)
        {
            _alignedFor.Clear();
        }

        ForgetHeard();
        ForgetNames();
        ForgetCorrections();
        EndInterim();

        // A run abandoned between the scan and the placing would otherwise leave six hundred
        // megabytes of model loaded with nothing left to do with it.
        ForgetAlignment("the transcript was discarded");

        _rawSegments = [];
        _lastTurns = null;

        SetTranscript([]);
        ProvisionalText = string.Empty;
        Progress = 0;
        SourceName = "Transcript";
        Status = "Discarded.";
    }

    /// <summary>What the app is doing right now, shown in the status bar.</summary>
    public string Status
    {
        get => _status;
        private set => Set(ref _status, value);
    }

    /// <summary>Where the models are running, so the user can see the NPU is actually in use.</summary>
    public string HardwareSummary
    {
        get => _hardwareSummary;
        private set => Set(ref _hardwareSummary, value);
    }

    /// <summary>Committed transcript text.</summary>
    public string Transcript
    {
        get => _transcript;
        private set => Set(ref _transcript, value);
    }

    /// <summary>
    /// Words the model may still revise. Shown in a lighter style so the user can tell settled
    /// text from a guess that is about to change.
    /// </summary>
    public string ProvisionalText
    {
        get => _provisionalText;
        private set => Set(ref _provisionalText, value);
    }

    public double Progress
    {
        get => _progress;
        private set => Set(ref _progress, value);
    }

    public bool IsBusy
    {
        get => _busy;
        private set
        {
            Set(ref _busy, value);
        }
    }

    public bool IsRecording
    {
        get => _recording;
        private set => Set(ref _recording, value);
    }

    /// <summary>
    /// True while the model is loading and the microphone is not yet running.
    /// <para>
    /// This is its own state rather than a flavour of <see cref="IsBusy"/> because it is the one
    /// moment the user must not speak. Loading the QNN sessions takes seconds, and anything said
    /// before the microphone starts is gone — not delayed, gone.
    /// </para>
    /// </summary>
    public bool IsPreparing
    {
        get => _preparing;
        private set => Set(ref _preparing, value);
    }

    /// <summary>
    /// Probes the machine and works out the plan. Runs once at startup; the result is shown in
    /// the UI rather than hidden, because "is it using the NPU?" is the question everyone asks.
    /// </summary>
    public async Task InitialiseAsync()
    {
        Status = "Checking hardware…";

        // Qualcomm's provider comes from Windows ML's catalog, fetched once from Microsoft on the
        // first run that finds it missing. After that this registers what is already installed
        // and reaches no network.
        if (WindowsMl.InUse)
        {
            var providers = await Task.Run(() => WindowsMl.Prepare());
            if (providers.NpuMissing)
            {
                Status = "Fetching the NPU provider from Microsoft (once)…";
                providers = await Task.Run(() => WindowsMl.Prepare(allowDownload: true, Stage));
            }

            // Whether the NPU is in the plan turns on this line, so it is in every launch's log.
            Stage($"Windows ML: {providers.Detail}");
        }

        var capabilities = await Task.Run(() => DeviceProbe.Probe(_modelRoot));
        _capabilities = capabilities;
        _basePlan = AcceleratorPlanner.Plan(capabilities);
        _plan = Paced(_basePlan);
        Raise(nameof(PaceDescription));

        // Where the work will run, but not which weights: that is not known until they are
        // opened, and naming the size the planner asked for is how the window spent a session
        // claiming medium.en while running large-v3-turbo.
        AnnounceHardware();
        Status = _plan.Warnings.Count == 0
            ? "Ready."
            : $"Ready, with {_plan.Warnings.Count} warning(s). Run localscribe-doctor for detail.";

        _npuAlignerPreparing ??= PrepareNpuAlignerAsync();
        _gpuAlignerPreparing ??= PrepareGpuAlignerAsync();

        if (_waitingFor is { Count: > 0 } held)
        {
            _waitingFor = null;
            await TranscribeFilesAsync(held).ConfigureAwait(true);
        }
    }

    /// <summary>
    /// Transcription's share of the one continuous progress bar on a file run; the finish
    /// stages own the rest. Roughly proportional on the reference recordings, and the exact
    /// split matters less than the bar never running backwards.
    /// </summary>
    private const double TranscriptionShare = 0.6;

    /// <summary>
    /// A file opened before there was anything to transcribe it with, kept until there is.
    /// <para>
    /// One, not a queue: opening a second file before the first has started means the second is
    /// the one wanted. Several files opened together are one recording, and wait as one.
    /// </para>
    /// </summary>
    private IReadOnlyList<string>? _waitingFor;

    /// <summary>
    /// Transcribes the open recording again, in English this time, or back as spoken.
    /// <para>
    /// A second pass over the audio rather than a translation of the text. Whisper renders
    /// English in the same pass that recognises speech, so there is nothing to translate
    /// afterwards — and going back is the same work in the other direction.
    /// </para>
    /// </summary>
    public async Task TranslateAgainAsync(bool intoEnglish)
    {
        if (_sourcePaths is not { Count: > 0 } paths || IsBusy)
        {
            return;
        }

        TranslateToEnglish = intoEnglish;

        await TranscribeFilesAsync(paths).ConfigureAwait(true);
    }

    /// <summary>Where the open recording was read from, in order, so it can be transcribed again.</summary>
    private IReadOnlyList<string>? _sourcePaths;

    /// <summary>Transcribes a file from disk.</summary>
    public Task TranscribeFileAsync(string path) => TranscribeFilesAsync([path]);

    /// <summary>
    /// Transcribes several files as one recording, in the order given: the parts a recorder split
    /// a long session into, or a meeting recorded in pieces. Joined end to end before anything
    /// runs, so the transcript, its times, the speakers and the saved archive are one recording's,
    /// and a speaker heard in the first part is the same speaker in the last. The order is the
    /// caller's to decide; <see cref="RecordingOrder"/> proposes one.
    /// </summary>
    public async Task TranscribeFilesAsync(IReadOnlyList<string> paths)
    {
        ArgumentNullException.ThrowIfNull(paths);

        if (paths.Count == 0)
        {
            return;
        }

        // A run already under way owns the transcript, the audio and the cancellation; one
        // started over it would take all three and leave the first beyond reach. The windows
        // disable Open while busy, but a sheet confirmed late does not ask them first.
        if (IsBusy || IsRecording || IsPreparing)
        {
            Status = "Already working — wait for this one to finish, or stop it, before opening another.";
            return;
        }

        if (_plan is null)
        {
            // Held rather than refused. A file is still there in a few seconds' time, and the
            // alternative is telling somebody who has just opened one to open it again — which
            // reads as the app having ignored them, because from where they sit it did.
            //
            // The microphone is the opposite case and stays refused: audio arriving before there
            // is anything to transcribe it with is audio lost, and a recording that silently
            // began late would be worse than one that plainly did not start.
            _waitingFor = paths;
            Status = $"{NameOf(paths)} is queued — still checking hardware.";
            return;
        }

        _runStarted = System.Diagnostics.Stopwatch.GetTimestamp();
        IsBusy = true;
        Progress = 0;
        SetTranscript([]);
        _rawSoFar = [];
        _timedHead = [];
        _timedHeadCovers = 0;
        UsableThroughSeconds = 0;
        ForgetHeard();
        ForgetNames();
        ForgetCorrections();
        EndInterim();

        lock (_frontierGate)
        {
            _scanPartial = null;
            _scanFrontierSeconds = 0;
        }

        _cancellation = new CancellationTokenSource();
        RunOutcome? outcome = null;

        try
        {
            var audio = await LoadInOrderAsync(paths, _cancellation.Token);

            SourceName = NameOf(paths);
            _audio = audio;
            _sourcePaths = paths;

            // Held so a line in the transcript can be clicked and heard. The timings refer to
            // these samples, not to the file, which is why the decoded audio is what is kept.
            Player.Load(audio);

            // The scan is the pipeline's long pole and needs only the audio. Where the
            // transcriber's heavy half runs on the accelerator with the CPU near idle, the two
            // overlap from here, and the finish stages collect a scan that is usually already
            // done — measured on a 63-second file on Windows: the scan alone was 41 seconds,
            // transcription 12. On the Mac the scan waits; see ScanAfterTranscription.
            BeginSteps(ProgressStepState.Working, ProgressStepState.Waiting);

            _scanFraction = 0;
            _scanProgressTarget = null;

            // Raised before the scan starts rather than with the transcriber, so the scan's
            // first window already waits its turn on the NPU.
            _streamingText = true;
            _scanInFlight = ScanAfterTranscription
                ? null
                : ScanForWordsAsync(
                    audio,
                    new Progress<double>(fraction =>
                    {
                        _scanFraction = fraction;
                        _scanProgressTarget?.Invoke(fraction);
                    }),
                    _cancellation.Token);

            _turnsFraction = 0;
            _turnsProgressTarget = null;
            _turnsInFlight = DiarizeEarly
                ? ShowSpeakersWhenFoundAsync(FindTurnsAsync(
                    audio,
                    speakers: null,
                    new Progress<double>(fraction =>
                    {
                        _turnsFraction = fraction;
                        _turnsProgressTarget?.Invoke(fraction);
                    })))
                : null;

            // Beside the scan, the lane that makes its progress usable: the head of the
            // transcript gains real word times while the tail is still being scanned.
            _ = RunProgressiveTimingAsync(_cancellation.Token);

            Status = IsModelReady ? "Preparing…" : "Loading the model…";
            var transcriber = await Task.Run(() => TranscriberFor(_plan), _cancellation.Token);
            var pipeline = new TranscriptionPipeline(transcriber);

            Status = $"Transcribing with {transcriber.Description}…";

            // Each window's text as it lands, rather than a bare percentage. A long file is
            // otherwise several minutes of a progress bar and nothing to read.
            var streamed = new List<TranscriptSegment>();

            // What the transcriber wrote, untrimmed, only so the stage log can say what the
            // trim saved a reader from seeing vanish.
            var asWritten = new List<string>();

            var progress = new Progress<TranscriptionProgress>(update =>
            {
                Progress = update.Fraction * TranscriptionShare;

                Status = $"{RawTranscriptLabel}… {update.ChunksCompleted} of {update.ChunksTotal} windows";
                SetStep(RawTranscriptStep, ProgressStepState.Working, update.Fraction);

                if (update.LatestText.Length > 0
                    && update.LatestEndSeconds > update.LatestStartSeconds)
                {
                    // The window's real range, not window-number-times-thirty: windows overlap
                    // by two seconds, and the arithmetic stamp ran ninety seconds late by the
                    // end of a long recording — every streamed anchor beyond the aligner's
                    // reach, which is why the in-progress sync was so much worse than the
                    // finished one.
                    // Trimmed of the seam it shares with the window before and of any loop, by
                    // the stitcher's own rules, so a reader does not watch every seam doubled
                    // until the end and the progressive pass does not time words twice.
                    asWritten.Add(update.LatestText);
                    var text = StreamedText.Trim(streamed.Count > 0 ? streamed[^1].Text : null, update.LatestText);

                    if (text.Length == 0)
                    {
                        return;
                    }

                    streamed.Add(new TranscriptSegment(
                        text,
                        update.LatestStartSeconds,
                        update.LatestEndSeconds));

                    // The progressive pass times a prefix of exactly this list, so the raw
                    // tail must be these segments, not a rebuilt approximation — and the
                    // timed head it has already published must survive this update, or the
                    // transcript would visibly un-time itself once a window.
                    var raws = streamed.ToList();
                    _rawSoFar = raws;

                    // Before publishing, so the window drawing this update already finds the
                    // window's words timed and clickable.
                    HearFrom(transcriber);

                    PublishInterim([.. _timedHead, .. raws.Skip(_timedHeadCovers)]);
                }
            });

            Transcript transcript;

            _labelsLogged = false;
            _clickableLogged = false;

            Stage($"transcription started: {SourceName}, {audio.DurationSeconds:F0} s, "
                + $"{_plan?.CpuBudget.IntraOpThreads} threads, diarize early {DiarizeEarly}, scan after {ScanAfterTranscription}");

            try
            {
                using (Working(ModelRoles.Transcription))
                {
                    transcript = await pipeline.TranscribeAsync(audio, progress, _cancellation.Token, RequestedTask);
                }
            }
            finally
            {
                _streamingText = false;
            }

            Stage("transcription ended");
            SetStep(RawTranscriptStep, ProgressStepState.Done, 1);

            {
                var finished = transcript.FullText;
                var (before, _) = StreamedText.Compare(string.Join(" ", asWritten), finished);
                var (after, missing) = StreamedText.Compare(string.Join(" ", streamed.Select(s => s.Text)), finished);
                Stage($"streamed text against the finished: {after} words extra and {missing} missing, "
                    + $"{before} extra untrimmed");
            }

            // The last window's words, which the final progress update may not have carried,
            // and taken now because the transcriber may be released before the finish stages.
            HearFrom(transcriber);

            // Now, rather than before: what language this is could not be known until it had been
            // listened to, and offering to translate before that would have been a guess.
            SpokenLanguage = transcriber.DetectedLanguage;

            // The speech model's gigabytes go back before the finish stages: the scan owns
            // the CPU for minutes while the engine sits idle, and on a 16 GB machine
            // idle-but-resident is what pushed a long recording into swap, starved the scan,
            // and put every word on an estimate.
            ReleaseTranscriberIfCheap();

            await FinishTranscriptAsync(
                transcript.Segments, audio, _cancellation.Token, TranscriptionShare);

            Status = DoneStatus();
            Stage("done");
            outcome = Succeeded();
        }
        catch (OperationCanceledException exception)
            when (_cancellation?.IsCancellationRequested != true)
        {
            // A cancellation nobody asked for is an engine failure wearing a costume —
            // HttpClient reports a timeout this way, and so can a binding tearing down.
            // Calling it "Cancelled." blamed the user for something they did not do and
            // threw away the evidence; the error file keeps the stack.
            Status = "Failed: the engine stopped mid-run without being asked to. "
                + $"Details in {Path.GetFileName(ErrorLogPath)}.";
            LogError(exception);
            outcome = new RunOutcome(SourceName, false, Status);
        }
        catch (OperationCanceledException)
        {
            Status = "Cancelled.";
        }
        catch (Exception exception)
        {
            // Surfacing the message beats a silent failure: most problems here are a missing
            // model file or an export whose signature does not match, and both say so plainly.
            Status = $"Failed: {exception.Message}";
            LogError(exception);
            outcome = new RunOutcome(SourceName, false, Status);
        }
        finally
        {
            // Cancelled before disposal so a scan left in flight by a failed run stops now,
            // rather than finishing later and writing another recording's scores over the
            // state a new operation is building. After a successful run the scan has already
            // been collected and the cancel touches nothing.
            _cancellation?.Cancel();
            _streamingText = false;
            _scanInFlight = null;
            _turnsInFlight = null;

            EndSteps();
            IsBusy = false;
            _cancellation?.Dispose();
            _cancellation = null;
        }

        if (outcome is not null)
        {
            RunEnded?.Invoke(outcome);
        }
    }

    private static string NameOf(IReadOnlyList<string> paths) =>
        RecordingOrder.CombinedName([.. paths.Select(Path.GetFileNameWithoutExtension).OfType<string>()]);

    /// <summary>
    /// Every file decoded, then joined end to end. No silence is put between them: a recorder that
    /// splits a session leaves none, and inventing some would push every later word off its sound.
    /// </summary>
    private async Task<PcmAudio> LoadInOrderAsync(IReadOnlyList<string> paths, CancellationToken cancellationToken)
    {
        var parts = new List<PcmAudio>(paths.Count);

        foreach (var (file, index) in paths.Select((file, index) => (file, index)))
        {
            var verb = AudioFileLoader.IsVideo(file) ? "Extracting audio" : "Loading audio";
            Status = paths.Count == 1 ? $"{verb}…" : $"{verb}… {index + 1} of {paths.Count}";
            parts.Add(await Task.Run(() => AudioFileLoader.Load(file), cancellationToken));
        }

        if (parts.Count == 1)
        {
            return parts[0];
        }

        var rate = parts[0].SampleRate;
        if (parts.Any(part => part.SampleRate != rate))
        {
            throw new InvalidDataException("These files decoded at different sample rates and cannot be joined.");
        }

        var samples = new float[parts.Sum(part => part.Samples.Length)];
        var at = 0;

        foreach (var (part, file) in parts.Zip(paths))
        {
            Stage($"joined {Path.GetFileName(file)} at {at / (double)rate:F1} s, {part.DurationSeconds:F1} s long");
            part.Samples.CopyTo(samples, at);
            at += part.Samples.Length;
        }

        return new PcmAudio(samples, rate);
    }

    /// <summary>One line per finishing-stage event, so a run that never assembles says which lane it waited on.</summary>
    public static string StageLogPath { get; } =
        Path.Combine(Path.GetTempPath(), "localscribe-stages.txt");

    private static readonly object StageGate = new();

    private static void Stage(string what)
    {
        try
        {
            // Serialised: lanes end on different threads, sometimes in the same instant, and
            // two unguarded appends once interleaved into a line that read "to wake".
            lock (StageGate)
            {
                File.AppendAllText(StageLogPath, $"{DateTime.Now:HH:mm:ss} {what}{Environment.NewLine}");
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // A diagnostic that cannot be written is not worth failing anything over.
        }
    }

    /// <summary>Where failures keep their stacks; the status line only has room for a verdict.</summary>
    public static string ErrorLogPath { get; } =
        Path.Combine(Path.GetTempPath(), "localscribe-errors.txt");

    private static void LogError(Exception exception)
    {
        try
        {
            File.AppendAllText(
                ErrorLogPath,
                $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {exception}{Environment.NewLine}{Environment.NewLine}");
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // A diagnostic that cannot be written is not worth failing anything over.
        }
    }

    /// <summary>
    /// Starts live transcription from the microphone.
    /// <para>
    /// The model is opened before the microphone, off the UI thread, and the user is told to
    /// wait until it is. This used to run the load synchronously on the click, which froze the
    /// window for about five seconds and started capturing only afterwards — so the opening
    /// words of every recording were lost, with nothing on screen to suggest they would be.
    /// </para>
    /// </summary>
    public async Task StartRecordingAsync()
    {
        // Recording is a decision made now, so it displaces a file that was only ever waiting.
        _waitingFor = null;

        if (_plan is null || IsRecording || IsPreparing || IsBusy)
        {
            return;
        }

        // Live work wants a smaller model than batch, so the plan is recomputed for this mode.
        var livePlan = Paced(AcceleratorPlanner.Plan(
            _capabilities ?? DeviceCapabilities.Unknown,
            PerformanceProfile.Considerate,
            WorkloadMode.Live));

        IsPreparing = true;
        Status = "Loading the model — wait for the go-ahead before speaking…";

        ITranscriber transcriber;

        try
        {
            transcriber = await Task.Run(() => TranscriberFor(livePlan));
        }
        catch (Exception exception)
        {
            IsPreparing = false;
            Status = $"Could not start listening: {exception.Message}";
            return;
        }

        _liveSession = new LiveTranscriptionSession(transcriber, task: RequestedTask);
        _cancellation = new CancellationTokenSource();
        _diagnostics = SessionDiagnostics.StartIfEnabled(livePlan.Summary, transcriber.Description);
        _liveCapture = [];

        // The previous recording goes now, not when this one produces its own. Everything that
        // reads _audio — playback, the speakers button, and now the diarizer that runs when this
        // recording stops — would otherwise be working from the last file opened, and a
        // recording that captures nothing would have its speakers taken from that instead.
        _audio = null;
        _segmentsBeforeSpeakers = [];

        lock (_alignedGate)
        {
            _alignedFor.Clear();
        }

        ForgetHeard();
        ForgetNames();
        ForgetCorrections();
        EndInterim();

        // A run abandoned between the scan and the placing would otherwise leave six hundred
        // megabytes of model loaded with nothing left to do with it.
        ForgetAlignment("a recording is starting");

        _rawSegments = [];
        _lastTurns = null;

        Player.Clear();
        SourceName = $"Recording {DateTime.Now:yyyy-MM-dd HH.mm}";

        // Guarded, because this is where capture genuinely fails: a device in use, no input
        // device at all, or — on macOS — microphone permission refused. Unguarded, the
        // exception escaped through the click handler and took the process with it, which
        // turns "the app needs a permission" into "the app crashed".
        try
        {
            _microphone = new MicrophoneCapture();
            _microphone.SamplesAvailable += OnSamplesAvailable;
            _microphone.Start();
        }
        catch (Exception exception)
        {
            _microphone?.Dispose();
            _microphone = null;

            var session = _liveSession;
            _liveSession = null;

            if (session is not null)
            {
                await session.DisposeAsync();
            }

            _cancellation?.Dispose();
            _cancellation = null;
            _diagnostics = null;
            _liveCapture = null;

            IsPreparing = false;
            Status = $"Could not start the microphone: {exception.Message}";
            return;
        }

        // Only now is anything the user says actually being captured, so this is the first
        // moment it is honest to say so.
        IsPreparing = false;
        IsRecording = true;
        Status = $"Listening — go ahead. ({transcriber.Description})";
    }

    /// <summary>
    /// The cached live transcriber, rebuilt only when the placement or model size changes.
    /// Called on a worker thread; opening ONNX sessions is slow and blocking.
    /// </summary>
    /// <summary>
    /// The loaded transcriber for a plan, opening it only if what is already loaded will not do.
    /// <para>
    /// One slot rather than a cache. Holding a second model would double the memory a QNN
    /// context binary occupies, which is over a gigabyte, to save a load that only happens when
    /// the user switches between recording and transcribing a file.
    /// </para>
    /// <para>
    /// Keyed on the resolved model directory rather than the plan's requested size. The plan
    /// asks for small.en when listening and medium.en for a file, and both may well resolve to
    /// the same weights on disk — reloading a gigabyte because a string differed would be a poor
    /// reason.
    /// </para>
    /// </summary>
    private ITranscriber TranscriberFor(ExecutionPlan plan)
    {
        // With an injected engine the ONNX directory is advice, not a requirement — a Mac with
        // only a whisper.cpp model on disk must not fail here for want of weights it will
        // never open.
        var directory = _openTranscriber is null
            ? ModelDirectoryFor(plan)
            : ModelLayout.Locate(
                _modelRoot, _capabilities?.Family ?? SocFamily.Unknown,
                plan.Encoder.Device, plan.WhisperModel);

        var key = $"{directory}|{plan.Encoder.Device}|{plan.Decoder.Device}|"
            + $"{plan.CpuBudget.IntraOpThreads}|{plan.NpuPower}|{plan.StrictProviderCheck}";

        // Two callers can arrive at once — a preload running while the user clicks record — and
        // opening the same model twice wastes both the time and the memory.
        _transcriberLock.Wait();

        try
        {
            if (_transcriber is not null && _transcriberKey == key)
            {
                return _transcriber;
            }

            _transcriber?.Dispose();
            _transcriber = null;
            _transcriberKey = null;

            var opened = _openTranscriber is not null
                ? _openTranscriber(plan, directory)
                : WhisperOnnxTranscriber.Load(directory!, plan);

            _transcriber = opened;
            _transcriberKey = key;

            // Only this engine shows its vocabulary. Without one to tell a name from an ordinary
            // word, the list of names would do harm, so it does nothing.
            if (opened is WhisperOnnxTranscriber whisper)
            {
                lock (_correctionsGate)
                {
                    _knowsWhole = whisper.KnowsWhole;
                    _spelling = null;
                }
            }

            // Said here rather than only after a preload, so the line is right however the model
            // came to be loaded.
            HardwareSummary = RosterSummary(opened.Description);

            return opened;
        }
        finally
        {
            _transcriberLock.Release();
        }
    }

    /// <summary>
    /// Lets go of the cached transcriber, but only where reopening is nearly free. The
    /// injected engines measured sub-second loads from a warm cache; the QNN engine keeps its
    /// slot, because its five-second open is the reason the cache exists.
    /// </summary>
    private void ReleaseTranscriberIfCheap()
    {
        if (_openTranscriber is null)
        {
            return;
        }

        _transcriberLock.Wait();

        try
        {
            _transcriber?.Dispose();
            _transcriber = null;
            _transcriberKey = null;
        }
        finally
        {
            _transcriberLock.Release();
        }
    }

    /// <summary>
    /// Opens the model this machine will use before anything asks for it.
    /// <para>
    /// A QNN context binary takes several seconds to load, and doing it on the click meant the
    /// first recording of a session began with a wait, and the first words after it were spoken
    /// into a microphone that was not running yet. Startup has that time going spare.
    /// </para>
    /// <para>
    /// The cost is memory: the model stays resident from launch rather than from first use. Set
    /// LOCALSCRIBE_NO_PRELOAD to trade the seconds back.
    /// </para>
    /// </summary>
    public async Task PreloadAsync()
    {
        // An injected engine is not preloaded: the reason this method exists is QNN's
        // five-second session open, and whisper.cpp measured 0.9 s from a warm cache —
        // preloading there spends gigabytes of residency from launch to save less than a
        // second, which on a 16 GB machine helped push a long transcription into swap.
        if (_plan is null
            || _openTranscriber is not null
            || Environment.GetEnvironmentVariable("LOCALSCRIBE_NO_PRELOAD") is { Length: > 0 })
        {
            return;
        }

        // The listening plan, because that is the path where waiting costs words rather than
        // patience. A file transcription reuses it when the weights resolve the same.
        var livePlan = Paced(AcceleratorPlanner.Plan(
            _capabilities ?? DeviceCapabilities.Unknown,
            PerformanceProfile.Considerate,
            WorkloadMode.Live));

        IsWarmingUp = true;
        Status = "Warming up…";

        try
        {
            var transcriber = await Task.Run(() => TranscriberFor(livePlan));

            IsModelReady = true;

            // The hardware line now names what was loaded rather than what was asked for. The
            // two differ whenever the installed weights are not the size the planner chose, and
            // reporting the request as though it were the result is how the window ended up
            // claiming medium.en while running large-v3-turbo.
            Status = "Ready.";
        }
        catch (Exception exception)
        {
            // Not fatal. The model will be opened on demand, slowly, and the failure will be
            // reported then with the context of what the user was trying to do.
            Status = $"Ready, but the model could not be preloaded: {exception.Message}";
        }
        finally
        {
            IsWarmingUp = false;
        }
    }

    /// <summary>
    /// Where this plan's weights live.
    /// <para>
    /// Keyed on the planned device, not the chip: a Snapdragon that ended up on the CPU needs
    /// the portable export, not the chipset binaries it does not have. And located rather than
    /// resolved, because the plan names a Whisper size while what is installed is whatever the
    /// user obtained — NPU builds arrive under their own names, and demanding an exact match
    /// hides a working model and sends the work to the CPU.
    /// </para>
    /// </summary>
    private string ModelDirectoryFor(ExecutionPlan plan)
    {
        var family = _capabilities?.Family ?? SocFamily.Unknown;

        return ModelLayout.Locate(_modelRoot, family, plan.Encoder.Device, plan.WhisperModel)
            ?? throw new DirectoryNotFoundException(
                $"No Whisper weights under {Path.Combine(_modelRoot, ModelLayout.FolderFor(family, plan.Encoder.Device))}. "
                + "Run 'localscribe-doctor --fetch-models' to download a portable set.");
    }

    /// <summary>Stops listening and commits the trailing words.</summary>
    public async Task StopRecordingAsync()
    {
        if (!IsRecording || _liveSession is null)
        {
            return;
        }

        IsRecording = false;

        // Unsubscribe before stopping. StopRecording does not promise that no further buffers
        // arrive — ones already captured still raise the event — and a handler that is mid-await
        // is running regardless.
        _microphone!.SamplesAvailable -= OnSamplesAvailable;
        _microphone.Stop();
        _microphone.Dispose();
        _microphone = null;

        var session = _liveSession;

        // Cleared first so any callback still in flight sees no session and returns rather than
        // pushing audio into one that is being torn down.
        _liveSession = null;

        try
        {
            var committed = await session.FinishAsync();

            // Shown straight away: the words the user just spoke should not wait behind the
            // stages that follow.
            SetTranscript(committed);
            ProvisionalText = string.Empty;

            // The recording becomes playable the moment it stops, on the same path a
            // transcribed file takes.
            if (_liveCapture is { Count: > 0 } captured)
            {
                _audio = new PcmAudio([.. captured]);
                _segmentsBeforeSpeakers = committed;

                Player.Load(_audio);
            }

            _liveCapture = null;

            // Diagnostics record what the model emitted, so they are written before anything
            // rewrites it.
            if (_diagnostics is not null)
            {
                _diagnostics.Finished(committed);
                Status = $"Stopped. Diagnostics written to {_diagnostics.Directory}";
                _diagnostics = null;
            }
            else
            {
                Status = "Stopped.";
            }

            // The same finishing a transcribed file gets. Without this a recording made in the
            // app never had its speakers worked out.
            _runStarted = System.Diagnostics.Stopwatch.GetTimestamp();
            IsBusy = true;
            BeginSteps(ProgressStepState.Done, ProgressStepState.Waiting);
            RunOutcome? outcome = null;

            try
            {
                await FinishTranscriptAsync(committed, _audio, _cancellation?.Token ?? default);
                Status = DoneStatus();
                Stage("done");
                outcome = Succeeded();
            }
            finally
            {
                EndSteps();
                IsBusy = false;
                Progress = 0;
            }

            if (outcome is not null)
            {
                RunEnded?.Invoke(outcome);
            }
        }
        catch (OperationCanceledException)
        {
            Status = "Stopped.";
        }
        finally
        {
            await session.DisposeAsync();

            _cancellation?.Dispose();
            _cancellation = null;
        }
    }

    private async void OnSamplesAvailable(float[] samples)
    {
        var session = _liveSession;
        if (session is null)
        {
            return;
        }

        try
        {
            _diagnostics?.Captured(samples);
            _liveCapture?.AddRange(samples);

            var update = await session.PushAsync(samples, _cancellation?.Token ?? default);
            if (update is not null)
            {
                ProvisionalText = update.Text;
                SetTranscript(session.CommittedSegments);

                _diagnostics?.Pass(update.Text, session.CommittedSegments);
            }
        }
        catch (OperationCanceledException)
        {
            // Expected when the user stops recording mid-pass.
        }
        catch (Exception exception)
        {
            Status = $"Live transcription failed: {exception.Message}";
        }
    }

    private void AnnounceHardware()
    {
        if (_plan is not { } plan)
        {
            return;
        }

        HardwareSummary = $"encoder on {plan.Encoder.Device}, decoder on {plan.Decoder.Device} · "
            + SpeakerEngineName();
    }

    /// <summary>
    /// The whole roster, not just the transcriber: the line people read to ask "what is doing
    /// this work" answers for the speakers too.
    /// </summary>
    private string RosterSummary(string transcriber) => $"{transcriber} · {SpeakerEngineName()}";

    private static string SpeakerEngineName() =>
        SpeakerEngines.Current == SpeakerEngine.Sortformer
            ? "Nemotron 3 speakers"
            : "pyannote speakers";

    /// <summary>Cancels whatever is running.</summary>
    public void Cancel() => _cancellation?.Cancel();

    /// <summary>
    /// Releases the cached transcriber and anything still capturing. The transcriber holds ONNX
    /// sessions and, on the NPU path, a context binary well over a gigabyte, so it is worth
    /// letting go of rather than leaving to process exit.
    /// </summary>
    public void Dispose()
    {
        _microphone?.Dispose();
        _microphone = null;

        _transcriber?.Dispose();
        _transcriber = null;
        _transcriberKey = null;
        _transcriberLock.Dispose();

        _cancellation?.Dispose();
        _cancellation = null;
    }

    /// <summary>
    /// Whether the scan waits for transcription to end (the finish stages start it when none
    /// is in flight) rather than starting with the audio.
    /// <para>
    /// The order is set by what makes the transcript usable first: speakers, then sync. On
    /// the M2 at Balanced, two runs each on the podcast, from the start of transcription —
    /// scan at load, speakers after transcription: labels at 120 and 92 s, done at 205 and
    /// 155 s. Speakers and scan both at load: labels at 80 and 39 s. Speakers at load, scan
    /// after transcription: labels at 18 and 11 s, done at 219 and 180 s. The scan on its own
    /// slows transcription a fifth here because Whisper's decoder shares the CPU with it, and
    /// with heard words every line is clickable without it. Windows keeps the overlap: its
    /// transcriber is on the NPU, the CPU is idle beside it, and with no heard words the scan
    /// is what makes its transcript clickable at all. Measured there too: with the scan held
    /// back, labels and the first clickable words came at 89 s instead of 32–40, and the run
    /// finished at 204 s instead of about 150.
    /// </para>
    /// <para>
    /// Still right with the scan on the Mac's GPU, measured on the podcast at Balanced, two runs
    /// each: scan after, done at 1:35 and 1:52 with labels at 26 and 41 s; scan alongside, done
    /// at 2:02 and 1:47 with labels at 118 and 103 s, because the GPU scan's CPU share and its
    /// memory traffic slowed Whisper and the speaker model both. The CPU scan after: 3:42 and 4:15.
    /// </para>
    /// <para>LOCALSCRIBE_SCAN_AFTER=1 or 0 overrides, so the order can be measured on any machine.</para>
    /// </summary>
    private static bool ScanAfterTranscription => Environment.GetEnvironmentVariable("LOCALSCRIBE_SCAN_AFTER") switch
    {
        "1" => true,
        "0" => false,
        _ => OperatingSystem.IsMacOS(),
    };

    /// <summary>The steps a run reports, in the words a person reads.</summary>
    public const string RawTranscriptLabel = "Raw transcript";

    public const string WhoSaidWhatLabel = "Figuring out who said what";

    /// <summary>
    /// The word-timing scan, under the name a reader sees. It is the step that tidies the
    /// transcript into something that follows the voice, and "alignment" means nothing to them.
    /// </summary>
    public const string CleanupLabel = "Cleanup";

    private const int RawTranscriptStep = 0;
    private const int WhoSaidWhatStep = 1;
    private const int CleanupStep = 2;

    public enum ProgressStepState
    {
        Waiting,
        Working,
        Done,
    }

    /// <summary>One step of a run: what it is called, where it stands, and how far along it is.</summary>
    public sealed record ProgressStep(string Label, ProgressStepState State, double Fraction, double? TookSeconds = null);

    private readonly object _stepGate = new();

    private readonly ProgressStep[] _steps =
    [
        new(RawTranscriptLabel, ProgressStepState.Waiting, 0),
        new(WhoSaidWhatLabel, ProgressStepState.Waiting, 0),
        new(CleanupLabel, ProgressStepState.Waiting, 0),
    ];

    private bool _stepsShown;

    /// <summary>When each step began, so each can say how long it took; null until it does.</summary>
    private readonly long?[] _stepStarted = new long?[3];

    /// <summary>When the run began, from the moment the user asked for it.</summary>
    private long _runStarted;

    /// <summary>How a run the user was waiting for ended. A run they cancelled does not count.</summary>
    /// <param name="SourceName">What was being transcribed.</param>
    /// <param name="Succeeded">False when it failed.</param>
    /// <param name="Message">How long it took, or what went wrong.</param>
    public sealed record RunOutcome(string SourceName, bool Succeeded, string Message);

    /// <summary>
    /// Raised when a run ends by itself, for a window that can tell someone who has gone away.
    /// Failure counts: having let it run in the background, they would otherwise wait for a
    /// result that is never coming.
    /// </summary>
    public event Action<RunOutcome>? RunEnded;

    private double RunSeconds => System.Diagnostics.Stopwatch.GetElapsedTime(_runStarted).TotalSeconds;

    private RunOutcome Succeeded() =>
        new(SourceName, true, RunTimes.Headline(RunSeconds, _audio?.DurationSeconds ?? 0));

    /// <summary>
    /// The run's steps, each with its own progress, or empty when no run is under way. Separate
    /// bars because the steps overlap and finish in no fixed order: one bar for all of them had
    /// to invent a single number, and a reader could not tell the part they were waiting on.
    /// </summary>
    public IReadOnlyList<ProgressStep> ProgressSteps
    {
        get
        {
            lock (_stepGate)
            {
                return _stepsShown ? [.. _steps] : [];
            }
        }
    }

    /// <summary>
    /// What the reader can already do, said while the run goes on: nothing here needs the run
    /// to finish, and a progress bar otherwise reads as an instruction to wait.
    /// </summary>
    public string? ProgressHint
    {
        get
        {
            lock (_stepGate)
            {
                if (!_stepsShown || !HasTranscript)
                {
                    return null;
                }
            }

            var correct = OffersWordCorrection ? ", right-click a word to correct it" : string.Empty;

            return SpeakerCount > 0
                ? $"No need to wait: select and copy the text now{correct}, and click a speaker's name to rename them."
                : $"No need to wait: select and copy the text now{correct}.";
        }
    }

    private void BeginSteps(ProgressStepState raw, ProgressStepState cleanup)
    {
        lock (_stepGate)
        {
            _steps[RawTranscriptStep] = _steps[RawTranscriptStep] with { State = raw, Fraction = raw == ProgressStepState.Done ? 1 : 0, TookSeconds = null };
            _steps[WhoSaidWhatStep] = _steps[WhoSaidWhatStep] with { State = ProgressStepState.Waiting, Fraction = 0, TookSeconds = null };
            _steps[CleanupStep] = _steps[CleanupStep] with { State = cleanup, Fraction = cleanup == ProgressStepState.Done ? 1 : 0, TookSeconds = null };
            Array.Clear(_stepStarted);
            _stepStarted[RawTranscriptStep] = raw == ProgressStepState.Working ? System.Diagnostics.Stopwatch.GetTimestamp() : null;
            _stepsShown = true;
        }

        Raise(nameof(ProgressSteps));
        Raise(nameof(ProgressHint));
    }

    private void EndSteps()
    {
        lock (_stepGate)
        {
            _stepsShown = false;
        }

        Raise(nameof(ProgressSteps));
        Raise(nameof(ProgressHint));
    }

    private void SetStep(int step, ProgressStepState state, double fraction)
    {
        lock (_stepGate)
        {
            // Whole percents only: the scan reports far more often than anyone can read.
            var was = _steps[step];
            var same = was.State == state && (int)(was.Fraction * 100) == (int)(fraction * 100);
            var took = was.TookSeconds;

            if (state == ProgressStepState.Working)
            {
                _stepStarted[step] ??= System.Diagnostics.Stopwatch.GetTimestamp();
            }
            else if (state == ProgressStepState.Done && took is null && _stepStarted[step] is { } started)
            {
                took = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalSeconds;
            }

            _steps[step] = was with { State = state, Fraction = fraction, TookSeconds = took };

            if (same)
            {
                return;
            }
        }

        Raise(nameof(ProgressSteps));
    }

    /// <summary>Marks a step as under way, and done when disposed, however it ends.</summary>
    private Finished RunningStep(int step)
    {
        SetStep(step, ProgressStepState.Working, 0);
        return new Finished(() => SetStep(step, ProgressStepState.Done, 1));
    }

    /// <summary>
    /// Reports straight through rather than through Progress&lt;T&gt;: a step's position has to
    /// be true when it is read, and posting it would let "done" arrive ahead of the last report.
    /// </summary>
    private sealed class StepProgress(MainViewModel owner, int step, IProgress<double>? inner) : IProgress<double>
    {
        public void Report(double value)
        {
            owner.SetStep(step, ProgressStepState.Working, value);
            inner?.Report(value);
        }
    }

    /// <summary>The models a window can show as working.</summary>
    [Flags]
    public enum ModelRoles
    {
        None = 0,
        Transcription = 1,
        Speakers = 2,
        Words = 4,
    }

    private readonly int[] _working = new int[3];

    /// <summary>
    /// Which models are running inference right now. Counted rather than flagged because
    /// stages overlap, and the first to finish must not switch off the other's light.
    /// </summary>
    public ModelRoles ActiveModels
    {
        get
        {
            var roles = IsRecording ? ModelRoles.Transcription : ModelRoles.None;

            for (var i = 0; i < _working.Length; i++)
            {
                if (Volatile.Read(ref _working[i]) > 0)
                {
                    roles |= (ModelRoles)(1 << i);
                }
            }

            return roles;
        }
    }

    private IDisposable Working(ModelRoles role)
    {
        var slot = System.Numerics.BitOperations.Log2((uint)role);
        Interlocked.Increment(ref _working[slot]);
        Raise(nameof(ActiveModels));

        return new Finished(() =>
        {
            Interlocked.Decrement(ref _working[slot]);
            Raise(nameof(ActiveModels));
        });
    }

    private sealed class Finished(Action onDispose) : IDisposable
    {
        private Action? _onDispose = onDispose;

        public void Dispose() => Interlocked.Exchange(ref _onDispose, null)?.Invoke();
    }

    private void Raise(string name) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    private void Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
        {
            return;
        }

        field = value;
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
    }
}

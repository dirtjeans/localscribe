using System.ComponentModel;
using LocalScribe.Core.Archive;
using LocalScribe.Core.Audio;
using LocalScribe.Core.Hardware;
using LocalScribe.Core.Transcription;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Documents;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Graphics;
using Windows.Storage.Pickers;
using WinRT.Interop;

namespace LocalScribe.App;

/// <summary>
/// The single window. Bindings are wired by hand rather than through XAML compiled bindings so
/// that the view model stays free of WinUI types and can be exercised without a UI host.
/// </summary>
public sealed partial class MainWindow : Window
{
    private readonly MainViewModel _viewModel = new();
    private readonly DispatcherQueue _dispatcher;
    private IReadOnlyList<ParagraphView> _paragraphs = [];

    /// <summary>Peaks the waveform is drawn from. Finer than the eye at any sane width.</summary>
    private const int PeakCount = 480;

    private string? _pendingFile;
    private float[] _peaks = [];
    private double _peaksFor = -1;
    private double _position;
    private bool _scrubbing;

    public MainWindow()
    {
        InitializeComponent();
        _dispatcher = DispatcherQueue.GetForCurrentThread();

        // The exe embeds the icon for Explorer and the taskbar, but an unpackaged window does
        // not read it for its own frame and shows the stock icon until told otherwise.
        AppWindow.SetIcon(Path.Combine(AppContext.BaseDirectory, "Assets", "localscribe.ico"));

        _viewModel.PropertyChanged += OnViewModelPropertyChanged;
        _viewModel.RunEnded += OnRunEnded;

        // This window does: right-click a word (see FillCorrectionMenu). The hint says so.
        _viewModel.OffersWordCorrection = true;

        SetUpTitleBar();
        WatchForReaderScrolling();
        AlertCheck.IsChecked = FinishedAlert.Wanted;

        // Words are drawn with a colour taken from the theme when the row is built, so a theme
        // changed afterwards leaves every paragraph in the old ink.
        TranscriptList.ActualThemeChanged += OnThemeChanged;

        _viewModel.Player.PositionChanged += OnPlaybackPosition;
        _viewModel.Player.Stopped += OnPlaybackStopped;
        _viewModel.Player.Failed += OnPlaybackFailed;

        AppWindow.Closing += OnWindowClosing;

        Closed += (_, _) =>
        {
            _viewModel.Player.PositionChanged -= OnPlaybackPosition;
            _viewModel.Player.Stopped -= OnPlaybackStopped;
            _viewModel.Player.Failed -= OnPlaybackFailed;
            _viewModel.RunEnded -= OnRunEnded;
            _viewModel.Dispose();
            FinishedAlert.Unregister();
        };

        SizeToContent();

        // Probe, then warm the model while the user is still reading the hardware line.
        _ = InitialiseAsync();
    }

    /// <summary>Initial window size, in logical pixels, before any display scaling.</summary>
    private const int InitialWidth = 1040;

    private const int InitialHeight = 720;

    /// <summary>
    /// Opens at a size the content actually needs, centred, rather than at the framework
    /// default.
    /// <para>
    /// Only the opening size — the window stays freely resizable, and a transcript long enough
    /// to want more room is exactly the case for dragging it larger. The width is set by the
    /// toolbar, which is the widest thing here and looks broken when its two groups collide;
    /// the height by wanting several paragraphs visible above the transport bar.
    /// </para>
    /// <para>
    /// Sized in logical pixels and scaled by the window's DPI, so that a 200% display gets a
    /// window of the same apparent size rather than one of half of it.
    /// </para>
    /// </summary>
    private void SizeToContent()
    {
        var handle = WindowNative.GetWindowHandle(this);
        var scale = GetDpiForWindow(handle) / 96.0;

        var width = (int)(InitialWidth * scale);
        var height = (int)(InitialHeight * scale);

        var area = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary);

        if (area is not null)
        {
            // Never larger than the screen it opens on. The chosen size is comfortable on a
            // laptop and too tall for a small one, and a window taller than the desktop puts its
            // own transport bar out of reach.
            width = Math.Min(width, area.WorkArea.Width);
            height = Math.Min(height, area.WorkArea.Height);
        }

        AppWindow.Resize(new SizeInt32(width, height));

        if (area is not null)
        {
            AppWindow.Move(new PointInt32(
                area.WorkArea.X + ((area.WorkArea.Width - width) / 2),
                area.WorkArea.Y + ((area.WorkArea.Height - height) / 2)));
        }
    }

    // DllImport rather than the newer LibraryImport, which generates unsafe marshalling code and
    // would mean turning unsafe on for the whole app to ask one number of one function.
    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);

    private async Task InitialiseAsync()
    {
        await _viewModel.InitialiseAsync();
        await _viewModel.PreloadAsync();

        // Anything handed to the window before the model was ready waited for this moment.
        if (_pendingFile is { } path)
        {
            _pendingFile = null;
            await _viewModel.TranscribeFileAsync(path);
        }
    }

    /// <summary>
    /// Transcribes a file as soon as the app is ready for it. Called for a file named on the
    /// command line or dropped on the window, both of which can arrive before the hardware has
    /// even been probed.
    /// </summary>
    public void OpenWhenReady(string path)
    {
        // Saved transcripts need no model, so they never wait for one.
        if (TranscriptArchive.IsArchive(path))
        {
            OpenArchive(path);
            return;
        }

        if (_viewModel.IsModelReady)
        {
            _ = _viewModel.TranscribeFileAsync(path);
            return;
        }

        _pendingFile = path;
    }

    /// <summary>
    /// Dropping a recording on the window is the shortest path from a file to a transcript, and
    /// the one that does not involve a picker.
    /// </summary>
    private async void OnDragOver(object sender, DragEventArgs e)
    {
        // Reading the items is asynchronous, and the answer is due when this handler returns.
        var deferral = e.GetDeferral();

        try
        {
            var paths = await DroppedPathsAsync(e.DataView);
            var opens = OpenFileButton.IsEnabled && paths.Any(path => IsRecording(path) || TranscriptArchive.IsArchive(path));

            e.AcceptedOperation = opens
                ? Windows.ApplicationModel.DataTransfer.DataPackageOperation.Copy
                : Windows.ApplicationModel.DataTransfer.DataPackageOperation.None;
            e.DragUIOverride.Caption = paths.Count > 1 ? "Transcribe these as one" : "Transcribe this";
            e.DragUIOverride.IsGlyphVisible = true;
        }
        finally
        {
            deferral.Complete();
        }
    }

    /// <summary>Dropped files open exactly as Open would open them, and only when Open could.</summary>
    private async void OnDrop(object sender, DragEventArgs e)
    {
        if (OpenFileButton.IsEnabled && await DroppedPathsAsync(e.DataView) is { Count: > 0 } paths)
        {
            await OpenPathsAsync(paths);
        }
    }

    private static async Task<List<string>> DroppedPathsAsync(Windows.ApplicationModel.DataTransfer.DataPackageView data)
    {
        if (!data.Contains(Windows.ApplicationModel.DataTransfer.StandardDataFormats.StorageItems))
        {
            return [];
        }

        var items = await data.GetStorageItemsAsync();
        return [.. items.OfType<Windows.Storage.StorageFile>().Select(file => file.Path)];
    }

    private static bool IsRecording(string path) =>
        AudioFileLoader.SupportedExtensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// One file opens as it always has. Several recordings are parts of one: their order is
    /// proposed from what they say about themselves and shown before anything runs.
    /// </summary>
    private async Task OpenPathsAsync(IReadOnlyList<string> chosen)
    {
        // Windows paths ignore case, so one file picked twice in different cases is still one.
        var paths = chosen.Distinct(StringComparer.OrdinalIgnoreCase).ToList();

        if (_choosingOrder || paths.Count == 0)
        {
            return;
        }

        if (paths.Count == 1)
        {
            await OpenPathAsync(paths[0]);
            return;
        }

        if (paths.Any(TranscriptArchive.IsArchive))
        {
            StatusText.Text = "Saved transcripts open one at a time; only recordings can be joined.";
            return;
        }

        if (paths.FirstOrDefault(path => !IsRecording(path)) is { } stranger)
        {
            StatusText.Text = $"{Path.GetFileName(stranger)} is not an audio or video file LocalScribe can read.";
            return;
        }

        // Open, Record and drop wait until the order is settled: reading the headers of files
        // that live only in OneDrive downloads them, and a run started meanwhile would have the
        // joined one started over it when the sheet was confirmed.
        _choosingOrder = true;
        UpdateRecordButton();
        StatusText.Text = $"Reading {paths.Count} files…";

        try
        {
            var proposal = await Task.Run(() => RecordingOrder.Decide([.. paths.Select(RecordingFacts.Read)]));
            StatusText.Text = _viewModel.Status;

            if (await OrderDialog.AskAsync(Content.XamlRoot, proposal) is not { } ordered)
            {
                return;
            }

            _choosingOrder = false;
            await _viewModel.TranscribeFilesAsync(ordered);
        }
        finally
        {
            _choosingOrder = false;
            UpdateRecordButton();
        }
    }

    /// <summary>True from opening several files until their order is confirmed or cancelled.</summary>
    private bool _choosingOrder;
    private async Task OpenPathAsync(string path)
    {
        // A saved transcript is opened, not transcribed again: it already has its words, its
        // timings and its speakers, and running the model over it would only spend minutes
        // arriving somewhere worse.
        if (TranscriptArchive.IsArchive(path))
        {
            OpenArchive(path);
            return;
        }

        if (!IsRecording(path))
        {
            StatusText.Text = $"{Path.GetFileName(path)} is not an audio or video file LocalScribe can read.";
            return;
        }

        await _viewModel.TranscribeFileAsync(path);
    }

    /// <summary>
    /// Marshals view-model changes onto the UI thread. Live transcription raises these from an
    /// audio capture thread, so this hop is required rather than defensive.
    /// </summary>
    private async void OnToggleTranslate(object sender, RoutedEventArgs e) =>
        await _viewModel.TranslateAgainAsync(TranslateButton.IsChecked == true);

    /// <summary>Shows the offer only when it would change something.</summary>
    private void ShowTranslateOffer() =>
        TranslateButton.Visibility = _viewModel.CanOfferTranslation
            ? Visibility.Visible
            : Visibility.Collapsed;

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        _dispatcher.TryEnqueue(() =>
        {
            switch (e.PropertyName)
            {
                case nameof(MainViewModel.CanOfferTranslation):
                    ShowTranslateOffer();
                    break;
                case nameof(MainViewModel.Status):
                    StatusText.Text = _viewModel.Status;

                    // The ellipsis keeps the layout honest; the tooltip keeps the words available.
                    ToolTipService.SetToolTip(StatusText, _viewModel.Status);
                    break;
                case nameof(MainViewModel.ProgressSteps):
                case nameof(MainViewModel.ProgressHint):
                    ShowSteps();
                    UpdateWorkBar();
                    break;
                case nameof(MainViewModel.HardwareSummary):
                    _models = ModelRoster.From(_viewModel.HardwareSummary, ModelRoot);
                    RenderModels();
                    break;
                case nameof(MainViewModel.ActiveModels):
                    RenderModels();
                    break;
                case nameof(MainViewModel.Paragraphs):
                    ShowParagraphs();
                    UpdateTitle();
                    break;
                case nameof(MainViewModel.HasTranscript):
                    CopyButton.IsEnabled = _viewModel.HasTranscript;
                    SaveButton.IsEnabled = _viewModel.HasTranscript;
                    DiscardButton.IsEnabled = _viewModel.HasTranscript;
                    SpeakersButton.IsEnabled = _viewModel.CanFindSpeakers;
                    UpdateTitle();
                    break;
                case nameof(MainViewModel.SpeakerCount):
                    UpdateSpeakerCount();
                    UpdateTitle();
                    break;
                case nameof(MainViewModel.ProvisionalText):
                    ProvisionalTextBlock.Text = _viewModel.ProvisionalText;
                    break;
                case nameof(MainViewModel.Progress):
                    ProgressBarControl.Value = _viewModel.Progress;
                    UpdateWorkBar();

                    // Re-judged on progress too, because the state the glow watches has no
                    // notification of its own: the player receives its audio a moment after
                    // IsBusy turns on, and the next progress report is the first sign of it.
                    UpdateGlow();
                    break;
                case nameof(MainViewModel.IsBusy):
                    // Open's enabling is UpdateRecordButton's, which weighs everything that holds it.
                    CancelButton.Visibility = _viewModel.IsBusy ? Visibility.Visible : Visibility.Collapsed;
                    UpdateRecordButton();
                    UpdateGlow();
                    UpdateTitle();
                    break;
                case nameof(MainViewModel.IsRecording):
                case nameof(MainViewModel.IsPreparing):
                case nameof(MainViewModel.IsWarmingUp):
                case nameof(MainViewModel.IsModelReady):
                    UpdateRecordButton();
                    UpdateGlow();
                    UpdateTitle();

                    // Recording lights the transcriber without a working-role change of its
                    // own: the microphone is the transcriber working.
                    RenderModels();
                    break;
            }
        });
    }

    /* ---- the title bar, the steps, the alert ------------------------------------------- */

    /// <summary>
    /// Moves the toolbar into the title bar, as the Mac window has it. Only the name in the
    /// middle drags the window; the buttons either side stay buttons. The caption buttons are
    /// drawn tall so they sit on the toolbar's line, and the last column keeps clear of them.
    /// </summary>
    private void SetUpTitleBar()
    {
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(TitleDragRegion);

        var bar = AppWindow.TitleBar;
        bar.PreferredHeightOption = TitleBarHeightOption.Tall;

        // The caption buttons over the toolbar's own background rather than a band of their own.
        bar.ButtonBackgroundColor = Microsoft.UI.Colors.Transparent;
        bar.ButtonInactiveBackgroundColor = Microsoft.UI.Colors.Transparent;
        PaintCaptionButtons();

        TitleBar.SizeChanged += (_, _) => FitCaptionColumn();
        TitleBar.ActualThemeChanged += (_, _) => PaintCaptionButtons();
        Activated += (_, _) => FitCaptionColumn();
    }

    /// <summary>
    /// The caption glyphs in the theme's ink. Given a transparent background, Windows has
    /// nothing to derive their colour from and drew them invisible.
    /// </summary>
    private void PaintCaptionButtons()
    {
        var dark = TitleBar.ActualTheme == ElementTheme.Dark;
        var ink = dark ? Microsoft.UI.Colors.White : Microsoft.UI.Colors.Black;
        var faint = dark ? Windows.UI.Color.FromArgb(255, 0x9A, 0x9A, 0x9A) : Windows.UI.Color.FromArgb(255, 0x76, 0x76, 0x76);
        var hover = dark ? Windows.UI.Color.FromArgb(0x18, 0xFF, 0xFF, 0xFF) : Windows.UI.Color.FromArgb(0x10, 0, 0, 0);
        var press = dark ? Windows.UI.Color.FromArgb(0x10, 0xFF, 0xFF, 0xFF) : Windows.UI.Color.FromArgb(0x0A, 0, 0, 0);

        var bar = AppWindow.TitleBar;
        bar.ButtonForegroundColor = ink;
        bar.ButtonHoverForegroundColor = ink;
        bar.ButtonPressedForegroundColor = ink;
        bar.ButtonInactiveForegroundColor = faint;
        bar.ButtonHoverBackgroundColor = hover;
        bar.ButtonPressedBackgroundColor = press;
    }

    /// <summary>The caption buttons' width, which Windows reports in device pixels.</summary>
    private void FitCaptionColumn()
    {
        var scale = TitleBar.XamlRoot?.RasterizationScale ?? 1;
        var inset = AppWindow.TitleBar.RightInset / scale;

        if (inset > 0)
        {
            CaptionColumn.Width = new GridLength(inset);
        }
    }

    /// <summary>
    /// The document's name, with how long it is and how many people are in it. The window's
    /// own title carries the name too, for the taskbar and Alt+Tab.
    /// </summary>
    private void UpdateTitle()
    {
        var named = _viewModel.HasTranscript || _viewModel.Player.HasAudio || _viewModel.IsRecording;
        var name = named ? _viewModel.SourceName : "LocalScribe";

        TitleText.Text = name;
        Title = named ? $"{name} — LocalScribe" : "LocalScribe";

        var facts = new List<string>();

        if (_viewModel.Player.HasAudio)
        {
            facts.Add(Core.Pipeline.RunTimes.Clock(_viewModel.Player.DurationSeconds));
        }

        if (_viewModel.SpeakerCount > 0)
        {
            facts.Add(_viewModel.SpeakerCount == 1 ? "1 speaker" : $"{_viewModel.SpeakerCount} speakers");
        }

        SubtitleText.Text = string.Join(" · ", facts);
        SubtitleText.Visibility = named && facts.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    /// <summary>Draws the run's steps, or takes them away when no run is under way.</summary>
    private void ShowSteps()
    {
        var steps = _viewModel.ProgressSteps;
        StepsPanel.Visibility = steps.Count > 0 ? Visibility.Visible : Visibility.Collapsed;

        if (steps.Count == 0)
        {
            return;
        }

        (TextBlock Label, TextBlock State, ProgressBar Bar)[] rows =
        [
            (StepLabel0, StepState0, StepBar0),
            (StepLabel1, StepState1, StepBar1),
            (StepLabel2, StepState2, StepBar2),
        ];

        for (var i = 0; i < rows.Length && i < steps.Count; i++)
        {
            var (label, state, bar) = rows[i];
            var step = steps[i];

            label.Text = step.Label;
            label.Opacity = step.State == MainViewModel.ProgressStepState.Waiting ? 0.5 : 1;
            bar.Value = step.State == MainViewModel.ProgressStepState.Done ? 1 : step.Fraction;
            state.Text = step.State switch
            {
                MainViewModel.ProgressStepState.Done when step.TookSeconds is { } took => $"✓ {Core.Pipeline.RunTimes.Clock(took)}",
                MainViewModel.ProgressStepState.Done => "✓",
                MainViewModel.ProgressStepState.Working => $"{(int)(step.Fraction * 100)}%",
                _ => string.Empty,
            };
        }

        ProgressHintText.Text = _viewModel.ProgressHint ?? string.Empty;
        ProgressHintText.Visibility = _viewModel.ProgressHint is null ? Visibility.Collapsed : Visibility.Visible;
    }

    /// <summary>
    /// The status bar's own progress: for loading, and for single jobs that have one number to
    /// give. A run shows its steps instead, and two bars for one run would disagree.
    /// </summary>
    private void UpdateWorkBar()
    {
        var single = _viewModel.Progress is > 0 and < 1 && _viewModel.ProgressSteps.Count == 0;
        ProgressBarControl.Visibility = ProgressBarControl.IsIndeterminate || single
            ? Visibility.Visible
            : Visibility.Collapsed;
    }

    private void OnAlertToggled(object sender, RoutedEventArgs e)
    {
        var wanted = AlertCheck.IsChecked == true;
        FinishedAlert.Wanted = wanted;

        if (wanted && FinishedAlert.Register() is { } why)
        {
            StatusText.Text = $"You'll get a sound and a flashing taskbar button instead of a notification. {why} "
                + "You can change this in Settings, under System > Notifications.";
        }
    }

    /// <summary>
    /// Says the run has ended, if that was asked for and nobody is looking at the window: the
    /// words on screen already say so to anyone who is.
    /// </summary>
    private void OnRunEnded(MainViewModel.RunOutcome outcome) =>
        _dispatcher.TryEnqueue(() =>
        {
            var window = WindowNative.GetWindowHandle(this);

            if (AlertCheck.IsChecked == true && GetForegroundWindow() != window)
            {
                FinishedAlert.Show(
                    window,
                    outcome.Succeeded ? $"{outcome.SourceName} is ready" : $"{outcome.SourceName} stopped",
                    outcome.Message);
            }
        });

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern nint GetForegroundWindow();

    /* ---- the models chip ------------------------------------------------------------- */

    private IReadOnlyList<ModelEntry> _models = [];

    /// <summary>The roles lit when the chip was last drawn, so an unchanged state draws nothing.</summary>
    private MainViewModel.ModelRoles? _shownActive;

    private IReadOnlyList<ModelEntry> _shownModels = [];

    private readonly List<Microsoft.UI.Xaml.Media.Animation.Storyboard> _pulses = [];

    /// <summary>The glow's purple, so the chip and the border say "working" in the same colour.</summary>
    private static readonly SolidColorBrush WorkingBrush =
        new(Windows.UI.Color.FromArgb(255, 0x8B, 0x5C, 0xF6));

    private static string ModelRoot => Path.Combine(AppContext.BaseDirectory, "models");

    /// <summary>
    /// Draws the chip and its panel, lighting whichever models are running inference now.
    /// Rebuilt whole at stage boundaries — a handful of times a run — which is simpler than
    /// keeping controls to toggle and costs nothing at that rate.
    /// </summary>
    private void RenderModels()
    {
        var active = _viewModel.ActiveModels;

        if (active == _shownActive && ReferenceEquals(_models, _shownModels))
        {
            return;
        }

        _shownActive = active;
        _shownModels = _models;

        foreach (var pulse in _pulses)
        {
            pulse.Stop();
        }

        _pulses.Clear();
        ModelsChipRow.Children.Clear();
        ModelsPanel.Children.Clear();

        if (_models.Count == 0)
        {
            ModelsChip.Visibility = Visibility.Collapsed;
            return;
        }

        ModelsChip.Visibility = Visibility.Visible;

        // Faded at rest so it never competes with the status line; while a model works the
        // chip comes up to full strength, which is the moment it is worth looking at.
        var resting = active == MainViewModel.ModelRoles.None;
        ModelsChip.Opacity = resting ? 0.7 : 1;

        var quiet = (Brush)Application.Current.Resources["TextFillColorSecondaryBrush"];
        var animate = new Windows.UI.ViewManagement.UISettings().AnimationsEnabled;

        for (var i = 0; i < _models.Count; i++)
        {
            var model = _models[i];
            var working = (model.Role & active) != 0;

            if (i > 0)
            {
                // Spaced by margin: a caption's surrounding spaces do not survive layout, and
                // the names ran into the dots.
                ModelsChipRow.Children.Add(new TextBlock
                {
                    Text = "·",
                    FontSize = 12,
                    Foreground = quiet,
                    Opacity = 0.6,
                    Margin = new Thickness(6, 0, 6, 0),
                    VerticalAlignment = VerticalAlignment.Center,
                });
            }

            if (working)
            {
                var dot = new Microsoft.UI.Xaml.Shapes.Ellipse
                {
                    Width = 6,
                    Height = 6,
                    Fill = WorkingBrush,
                    Margin = new Thickness(0, 0, 4, 0),
                    VerticalAlignment = VerticalAlignment.Center,
                };

                ModelsChipRow.Children.Add(dot);

                // The breathing dot says "still going" where a static one only says "was".
                // Still for anyone who has turned animations off.
                if (animate)
                {
                    _pulses.Add(Pulse(dot));
                }
            }

            var label = new TextBlock
            {
                Text = model.Name,
                FontSize = 12,
                FontWeight = working ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal,
                Foreground = working ? WorkingBrush : quiet,
                Opacity = working || resting ? 1 : 0.6,
                VerticalAlignment = VerticalAlignment.Center,
            };

            // Said as well as shown: colour and a dot mean nothing to a screen reader.
            Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(
                label, working ? $"{model.Name}, working now" : model.Name);

            ModelsChipRow.Children.Add(label);
        }

        ToolTipService.SetToolTip(ModelsChip, resting
            ? "The models doing the work, and where each runs"
            : "Lit: the models working right now. Click for detail.");

        var lit = _models.Where(model => (model.Role & active) != 0).Select(model => model.Name).ToList();
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(ModelsChip, lit.Count == 0
            ? "Models in use: " + string.Join(", ", _models.Select(model => model.Name))
            : "Working now: " + string.Join(", ", lit));

        ModelsPanel.Children.Add(new TextBlock
        {
            Text = "Models in use",
            Style = (Style)Application.Current.Resources["BodyStrongTextBlockStyle"],
        });

        foreach (var model in _models)
        {
            var working = (model.Role & active) != 0;

            ModelsPanel.Children.Add(new StackPanel
            {
                Spacing = 2,
                Children =
                {
                    new TextBlock
                    {
                        Text = working ? $"{model.Title} — working now" : model.Title,
                        Style = (Style)Application.Current.Resources["CaptionTextBlockStyle"],
                        FontWeight = working ? Microsoft.UI.Text.FontWeights.SemiBold : Microsoft.UI.Text.FontWeights.Normal,
                        Foreground = working ? WorkingBrush : quiet,
                    },
                    new TextBlock
                    {
                        Text = model.Detail,
                        TextWrapping = TextWrapping.Wrap,
                        IsTextSelectionEnabled = true,
                    },
                },
            });
        }
    }

    private static Microsoft.UI.Xaml.Media.Animation.Storyboard Pulse(UIElement dot)
    {
        var fade = new Microsoft.UI.Xaml.Media.Animation.DoubleAnimation
        {
            From = 1,
            To = 0.25,
            Duration = new Duration(TimeSpan.FromMilliseconds(750)),
        };

        Microsoft.UI.Xaml.Media.Animation.Storyboard.SetTarget(fade, dot);
        Microsoft.UI.Xaml.Media.Animation.Storyboard.SetTargetProperty(fade, "Opacity");

        var pulse = new Microsoft.UI.Xaml.Media.Animation.Storyboard
        {
            AutoReverse = true,
            RepeatBehavior = Microsoft.UI.Xaml.Media.Animation.RepeatBehavior.Forever,
        };

        pulse.Children.Add(fade);
        pulse.Begin();
        return pulse;
    }

    /// <summary>
    /// Puts the number of speakers found on the button that edits them.
    /// <para>
    /// Diarization is the step most likely to be quietly wrong, and wrong in a way that is
    /// obvious to the person who was in the room and invisible in a status line they have
    /// already scrolled past. Two people talking and a badge reading 5 is a whole diagnosis at a
    /// glance, and the fix is behind the button it is sitting on.
    /// </para>
    /// </summary>
    private void UpdateSpeakerCount()
    {
        var count = _viewModel.SpeakerCount;

        SpeakerCountText.Text = count.ToString();
        SpeakerCountBadge.Visibility = count > 0 ? Visibility.Visible : Visibility.Collapsed;

        ToolTipService.SetToolTip(
            SpeakersButton,
            count == 0
                ? "Work out who spoke"
                : $"{count} {(count == 1 ? "speaker" : "speakers")} found — click to rename or recount");
    }

    /// <summary>
    /// Reflects the three states the record button actually has. Preparing is not recording:
    /// the microphone is not running yet, and anything said now is lost rather than delayed, so
    /// it must not look like it is listening.
    /// </summary>
    private void UpdateRecordButton()
    {
        if (_viewModel.IsPreparing)
        {
            StartButton.Visibility = Visibility.Visible;
            StopButton.Visibility = Visibility.Collapsed;

            StartLabel.Text = "Getting ready…";
            StartIcon.Glyph = "";                  // stopwatch
            StartButton.IsEnabled = false;
            EmptyRecordButton.IsEnabled = false;
            OpenFileButton.IsEnabled = false;
            EmptyOpenButton.IsEnabled = false;
            ProgressBarControl.IsIndeterminate = true;
            UpdateWorkBar();

            ShowCue(
                WaitBackground,
                "Wait — not recording yet",
                "Loading the model. The microphone is off, so anything said now is lost rather "
                + "than queued.",
                pulse: false);
            return;
        }

        // Warming up needs no banner. The moving bar and the status line already say it, and the
        // banner style is reserved for the two states that are instructions to act on — hold off,
        // speak now.
        if (_viewModel.IsWarmingUp)
        {
            StartButton.Visibility = Visibility.Visible;
            StopButton.Visibility = Visibility.Collapsed;

            StartLabel.Text = "Record";
            StartIcon.Glyph = "";                // microphone

            // Greyed out rather than live but useless. Recording cannot start before the model
            // is loaded, so an enabled button would take the click and appear to do nothing;
            // disabled, with the reason on hover, says so where the user is already looking.
            StartButton.IsEnabled = false;
            EmptyRecordButton.IsEnabled = false;
            ToolTipService.SetToolTip(
                StartButton,
                "Warming up — the model takes a few seconds the first time");

            // The file picker stays open. Choosing a recording takes long enough that the load
            // finishes underneath it, and a run queued meanwhile simply waits.
            OpenFileButton.IsEnabled = !_choosingOrder;
            EmptyOpenButton.IsEnabled = !_choosingOrder;

            ProgressBarControl.IsIndeterminate = true;
            UpdateWorkBar();
            PulseStoryboard.Stop();
            CueBanner.Visibility = Visibility.Collapsed;
            return;
        }

        ProgressBarControl.IsIndeterminate = false;
        UpdateWorkBar();

        // Red is the one colour that means recording, so it belongs on the control the user is
        // looking at when they wonder whether it is. The banner says the same thing in words;
        // this says it without being read.
        StartButton.Visibility = _viewModel.IsRecording ? Visibility.Collapsed : Visibility.Visible;
        StopButton.Visibility = _viewModel.IsRecording ? Visibility.Visible : Visibility.Collapsed;

        // Grey until a click would actually record: before the model is loaded, the button
        // took the click and then made the user watch it get ready — while anything they said
        // was lost, not queued. Busy transcribing a file is the same promise unkeepable.
        // Choosing the order of several files holds it too: a recording started under the sheet
        // would have the joined run started over it when the sheet was confirmed.
        var canRecord = _viewModel.IsModelReady && !_viewModel.IsBusy && !_choosingOrder;

        StartButton.IsEnabled = canRecord;
        EmptyRecordButton.IsEnabled = canRecord;
        ToolTipService.SetToolTip(
            StartButton,
            canRecord
                ? "Record from the microphone, transcribing as you speak"
                : _viewModel.IsBusy
                    ? "Busy with the current transcription"
                    : "Loading the speech model — recording will be ready in a moment");
        StartLabel.Text = "Record";
        StartIcon.Glyph = "";                      // microphone
        OpenFileButton.IsEnabled = !_viewModel.IsRecording && !_viewModel.IsBusy && !_choosingOrder;
        EmptyOpenButton.IsEnabled = OpenFileButton.IsEnabled;

        if (_viewModel.IsRecording)
        {
            RecordingDotStoryboard.Begin();
            ShowCue(
                ListenBackground,
                "Speak now — listening",
                "The microphone is live and everything is being transcribed on this machine.",
                pulse: true);
        }
        else
        {
            RecordingDotStoryboard.Stop();
            PulseStoryboard.Stop();
            CueBanner.Visibility = Visibility.Collapsed;
        }
    }

    /// <summary>
    /// Saturated fills with white text rather than theme brushes. This is the one signal in the
    /// window that has to survive being glanced at, and a subtle tint that adapts to light and
    /// dark adapts itself into invisibility.
    /// </summary>
    private static readonly SolidColorBrush WaitBackground =
        new(Windows.UI.Color.FromArgb(255, 0xB4, 0x53, 0x09));   // amber

    private static readonly SolidColorBrush ListenBackground =
        new(Windows.UI.Color.FromArgb(255, 0x15, 0x80, 0x3D));   // green

    /// <summary>
    /// Slate, and deliberately quieter than the other two. Those carry instructions the user has
    /// to act on — hold off, speak now — and shout accordingly. This one is the app explaining
    /// itself, which is worth saying and not worth alarming anyone about.
    /// </summary>
    private static readonly SolidColorBrush WarmingBackground =
        new(Windows.UI.Color.FromArgb(255, 0x3F, 0x4A, 0x5A));

    private void ShowCue(SolidColorBrush background, string title, string detail, bool pulse)
    {
        CueBanner.Background = background;
        CueTitle.Text = title;
        CueDetail.Text = detail;
        CueBanner.Visibility = Visibility.Visible;

        // Motion registers before either colour or words do, so it is reserved for the state
        // where acting on it matters: the microphone being live.
        if (pulse)
        {
            PulseStoryboard.Begin();
        }
        else
        {
            PulseStoryboard.Stop();
            CueDot.Opacity = 1.0;
        }
    }

    /// <summary>
    /// Rebuilds the list. While text is still arriving, the tail is followed only for a reader
    /// who was already at the tail — anyone who has scrolled up is reading the head the
    /// progressive preview just made worth reading, and gets put back exactly where they were.
    /// </summary>
    private void ShowParagraphs()
    {
        var following = _viewModel.IsRecording || _viewModel.IsBusy;
        var scroller = TranscriptScroller();

        var atTail = scroller is null
            || scroller.ScrollableHeight < 1
            || scroller.VerticalOffset >= scroller.ScrollableHeight - 80;

        var offset = scroller?.VerticalOffset ?? 0;

        // Views are reused wherever the paragraph did not change, so a streaming update only
        // rebuilds the rows it actually altered — the growing tail, and a head row the moment
        // its timing arrives. Replacing the whole list rebuilt every visible container and
        // read as the transcript blinking once a window.
        var fresh = _viewModel.Paragraphs;
        var views = new List<ParagraphView>(fresh.Count);

        for (var i = 0; i < fresh.Count; i++)
        {
            views.Add(i < _paragraphs.Count && _paragraphs[i].Shows(fresh[i])
                ? _paragraphs[i]
                : new ParagraphView(fresh[i]));
        }

        var alive = new HashSet<ParagraphView>(views);

        foreach (var stale in _spokenWords.Keys.Where(view => !alive.Contains(view)).ToList())
        {
            _spokenWords.Remove(stale);
        }

        _realised.RemoveWhere(view => !alive.Contains(view));

        if (_lit is not null && !alive.Contains(_lit))
        {
            _lit = null;
            _markedWord = -1;
        }

        _paragraphs = views;
        OrderSpeakers();
        ApplySearch();

        if (following && _paragraphs.Count > 0)
        {
            if (atTail)
            {
                TranscriptList.ScrollIntoView(_paragraphs[^1]);
            }
            else if (scroller is not null)
            {
                // After the rebuild has laid out, or the restore lands on the old layout.
                _dispatcher.TryEnqueue(
                    DispatcherQueuePriority.Low,
                    () => scroller.ChangeView(null, offset, null, disableAnimation: true));
            }
        }

        ShowTransport();
    }

    private ScrollViewer? _transcriptScroller;

    /// <summary>The list's scroller, found once — rebuilds replace items, not the chrome.</summary>
    private ScrollViewer? TranscriptScroller()
    {
        if (_transcriptScroller is not null)
        {
            return _transcriptScroller;
        }

        var queue = new Queue<DependencyObject>();
        queue.Enqueue(TranscriptList);

        while (queue.Count > 0)
        {
            var next = queue.Dequeue();

            if (next is ScrollViewer found)
            {
                return _transcriptScroller = found;
            }

            for (var i = 0; i < Microsoft.UI.Xaml.Media.VisualTreeHelper.GetChildrenCount(next); i++)
            {
                queue.Enqueue(Microsoft.UI.Xaml.Media.VisualTreeHelper.GetChild(next, i));
            }
        }

        return null;
    }

    /// <summary>
    /// Shows the transport once there is something to play, and sizes the scrubber to it.
    /// </summary>
    private void ShowTransport()
    {
        var player = _viewModel.Player;

        if (!player.HasAudio || player.DurationSeconds <= 0)
        {
            TransportBar.Visibility = Visibility.Collapsed;
            _peaks = [];
            _peaksFor = -1;
            return;
        }

        TransportBar.Visibility = Visibility.Visible;
        UpdateTitle();

        // Recomputed only when the audio changes. It is a pass over every sample in the
        // recording, which is not something to do on a redraw.
        if (Math.Abs(_peaksFor - player.DurationSeconds) > 1e-6)
        {
            _peaks = _viewModel.WaveformPeaks(PeakCount);
            _peaksFor = player.DurationSeconds;
        }

        DrawWaveform();
    }

    /// <summary>
    /// Builds the waveform as one filled outline rather than hundreds of bars: a polygon across
    /// the peaks and back along their mirror. One shape for the layout engine to handle, instead
    /// of several hundred on every resize.
    /// </summary>
    private void DrawWaveform()
    {
        var width = Waveform.ActualWidth;
        var height = Waveform.ActualHeight;

        if (_peaks.Length < 2 || width <= 1 || height <= 1)
        {
            return;
        }

        var middle = height / 2;
        var points = new PointCollection();

        for (var i = 0; i < _peaks.Length; i++)
        {
            points.Add(new Windows.Foundation.Point(X(i, width), middle - Amplitude(i, middle)));
        }

        for (var i = _peaks.Length - 1; i >= 0; i--)
        {
            points.Add(new Windows.Foundation.Point(X(i, width), middle + Amplitude(i, middle)));
        }

        WaveformShape.Points = points;

        var played = new PointCollection();
        foreach (var point in points)
        {
            played.Add(point);
        }

        WaveformPlayed.Points = played;

        MovePlayhead(_position);
    }

    private double X(int index, double width) => index * width / (_peaks.Length - 1.0);

    /// <summary>
    /// A floor under every peak, so silence draws as a line rather than a gap. A waveform that
    /// disappears reads as missing audio rather than as quiet.
    /// </summary>
    private double Amplitude(int index, double middle) =>
        Math.Max(_peaks[index] * middle * 0.92, 1.0);

    /// <summary>Shows how far playback has got, by clipping the accent copy to it.</summary>
    private void MovePlayhead(double seconds)
    {
        var duration = _viewModel.Player.DurationSeconds;
        var width = Waveform.ActualWidth;

        if (duration <= 0 || width <= 1)
        {
            return;
        }

        var x = Math.Clamp(seconds / duration, 0, 1) * width;

        WaveformPlayed.Clip = new RectangleGeometry
        {
            Rect = new Windows.Foundation.Rect(0, 0, x, Math.Max(1, Waveform.ActualHeight)),
        };

        Playhead.Margin = new Thickness(Math.Max(0, x - 1), 0, 0, 0);

        TransportClock.Text =
            $"{TranscriptFormatter.Clock(seconds)} / {TranscriptFormatter.Clock(duration)}";
    }

    private void OnWaveformSizeChanged(object sender, SizeChangedEventArgs e)
    {
        DrawWaveform();
        DrawSearchMarks();
    }

    /// <summary>
    /// Marks on the waveform where the search term is said.
    /// <para>
    /// This is what turns the waveform into a map of the search rather than only of the sound:
    /// four marks spread across an hour tells you at a glance whether a topic came up once or
    /// ran through the whole meeting, which no amount of scrolling the text does.
    /// </para>
    /// </summary>
    private void DrawSearchMarks()
    {
        WaveformMarks.Children.Clear();

        var query = SearchBox.Text.Trim();
        var duration = _viewModel.Player.DurationSeconds;
        var width = Waveform.ActualWidth;
        var height = Waveform.ActualHeight;

        if (query.Length == 0 || duration <= 0 || width <= 1 || height <= 1)
        {
            return;
        }

        foreach (var (start, end) in _paragraphs.SelectMany(p => p.MatchSpans(query)))
        {
            var left = Math.Clamp(start / duration, 0, 1) * width;
            var right = Math.Clamp(end / duration, 0, 1) * width;

            // A brief mention is still a mention: a span narrower than this would be invisible,
            // so it is widened rather than left off the map.
            var markWidth = Math.Max(right - left, 3);

            var mark = new Microsoft.UI.Xaml.Shapes.Rectangle
            {
                Width = markWidth,
                Height = height,
                Fill = MarkBrush,
                RadiusX = 1,
                RadiusY = 1,
            };

            Canvas.SetLeft(mark, Math.Min(left, Math.Max(0, width - markWidth)));
            Canvas.SetTop(mark, 0);

            WaveformMarks.Children.Add(mark);
        }
    }

    /// <summary>
    /// The same yellow as the marks in the text, translucent so the waveform reads through it.
    /// One colour for one meaning: this is where the search term is.
    /// </summary>
    private static readonly SolidColorBrush MarkBrush =
        new(Windows.UI.Color.FromArgb(0x88, 0xFF, 0xC1, 0x07));

    /// <summary>
    /// A plain click on the waveform. Kept alongside the pointer handlers because a tap is a
    /// gesture the framework recognises whatever the pointer events did, and seeking by click is
    /// the thing most people will actually do with a waveform.
    /// </summary>
    private void OnWaveformTapped(object sender, TappedRoutedEventArgs e)
    {
        ScrubTo(e.GetPosition(Waveform).X, play: true);
        e.Handled = true;
    }

    private void OnWaveformPressed(object sender, PointerRoutedEventArgs e)
    {
        _scrubbing = true;
        Waveform.CapturePointer(e.Pointer);
        ScrubTo(e.GetCurrentPoint(Waveform).Position.X, play: false);
    }

    private void OnWaveformMoved(object sender, PointerRoutedEventArgs e)
    {
        if (_scrubbing)
        {
            ScrubTo(e.GetCurrentPoint(Waveform).Position.X, play: false);
        }
    }

    /// <summary>
    /// Releasing plays from where the pointer ended up. Dragging alone makes no sound, so the
    /// waveform can be used to read the transcript as well as to listen to it.
    /// </summary>
    private void OnWaveformReleased(object sender, PointerRoutedEventArgs e)
    {
        if (!_scrubbing)
        {
            return;
        }

        _scrubbing = false;
        Waveform.ReleasePointerCapture(e.Pointer);

        ScrubTo(e.GetCurrentPoint(Waveform).Position.X, play: true);
    }

    private void ScrubTo(double x, bool play)
    {
        var width = Waveform.ActualWidth;
        var duration = _viewModel.Player.DurationSeconds;

        if (width <= 1 || duration <= 0)
        {
            return;
        }

        var seconds = Math.Clamp(x / width, 0, 1) * duration;

        _position = seconds;
        MovePlayhead(seconds);
        HighlightAt(seconds);

        if (play || _viewModel.Player.IsPlaying)
        {
            StartPlayback(seconds);
        }
    }

    private void StartPlayback(double seconds)
    {
        // Asking to hear something takes the view back from the reader.
        _followPlayback = true;
        _viewModel.Player.PlayFrom(seconds);
        UpdatePlayIcon();
    }

    /// <summary>
    /// Whether the transcript follows the word being heard. Re-engaged by asking to hear
    /// something; surrendered the moment the reader scrolls. Told by their input, not by where
    /// the view ended up, which is the lesson the Mac window paid for: a test of "has the
    /// highlight left the viewport" never fires in a paragraph taller than the window, so every
    /// scroll the reader made was pulled straight back.
    /// </summary>
    private bool _followPlayback = true;

    /// <summary>True while a scroll this window started is still moving, so it is not mistaken for the reader's.</summary>
    private bool _scrollingForPlayback;

    /// <summary>Hands the view to the reader the moment they scroll it themselves, by any means.</summary>
    private void WatchForReaderScrolling()
    {
        // Handled events too: the list and the selectable text both claim these.
        TranscriptList.AddHandler(
            UIElement.PointerWheelChangedEvent,
            new PointerEventHandler((_, _) => _followPlayback = false),
            handledEventsToo: true);

        TranscriptList.AddHandler(
            UIElement.PointerPressedEvent,
            new PointerEventHandler((_, e) =>
            {
                if (InScrollBar(e.OriginalSource as DependencyObject))
                {
                    _followPlayback = false;
                }
            }),
            handledEventsToo: true);

        TranscriptList.AddHandler(
            UIElement.KeyDownEvent,
            new KeyEventHandler((_, e) =>
            {
                if (e.Key is Windows.System.VirtualKey.PageUp or Windows.System.VirtualKey.PageDown
                    or Windows.System.VirtualKey.Home or Windows.System.VirtualKey.End
                    or Windows.System.VirtualKey.Up or Windows.System.VirtualKey.Down)
                {
                    _followPlayback = false;
                }
            }),
            handledEventsToo: true);

        // Touch and the touchpad pan through direct manipulation, which raises no wheel event.
        TranscriptList.Loaded += (_, _) =>
        {
            if (TranscriptScroller() is { } scroller)
            {
                scroller.DirectManipulationStarted += (_, _) =>
                {
                    if (!_scrollingForPlayback)
                    {
                        _followPlayback = false;
                    }
                };

                scroller.ViewChanged += (_, e) =>
                {
                    if (!e.IsIntermediate)
                    {
                        _scrollingForPlayback = false;
                    }
                };
            }
        };
    }

    private static bool InScrollBar(DependencyObject? element)
    {
        for (var at = element; at is not null; at = VisualTreeHelper.GetParent(at))
        {
            if (at is ScrollBar)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Keeps the word being heard on screen with a few lines around it, scrolling only when it
    /// is about to leave. The word rather than its paragraph: a paragraph taller than the window
    /// brought into view shows its top, and the voice can be a screen further down.
    /// </summary>
    private void KeepPlayingWordInView()
    {
        const double context = 75;

        if (_lit is null || TranscriptScroller() is not { } scroller)
        {
            return;
        }

        if (TranscriptList.ContainerFromItem(_lit) is not ContentControl { ContentTemplateRoot: FrameworkElement root })
        {
            // Not even laid out, so well off screen: the list can bring the row, and the next
            // position lines the word up within it.
            TranscriptList.ScrollIntoView(_lit, ScrollIntoViewAlignment.Leading);
            return;
        }

        if (FindBodyText(root) is not { } body
            || !_spokenWords.TryGetValue(_lit, out var spans)
            || _markedWord < 0
            || _markedWord >= spans.Count
            || RunAt(body, spans[_markedWord].Offset) is not { } run)
        {
            return;
        }

        var rect = run.ContentStart.GetCharacterRect(LogicalDirection.Forward);
        var top = body.TransformToVisual(scroller).TransformPoint(new Windows.Foundation.Point(rect.X, rect.Y)).Y;
        var viewport = scroller.ViewportHeight;

        if (top >= context && top + rect.Height <= viewport - context)
        {
            return;
        }

        // A third of the way down, so what comes next is in view as well as what was just said.
        _scrollingForPlayback = true;
        scroller.ChangeView(null, Math.Max(0, scroller.VerticalOffset + top - (viewport / 3)), null);
    }

    /// <summary>The run holding a character of the block's text.</summary>
    private static Run? RunAt(TextBlock body, int offset)
    {
        var at = 0;

        foreach (var run in body.Inlines.OfType<Run>())
        {
            var length = run.Text?.Length ?? 0;

            if (offset < at + length)
            {
                return run;
            }

            at += length;
        }

        return null;
    }

    /// <summary>
    /// Shows what the button will do, read from the player rather than assumed.
    /// <para>
    /// Set from three code paths it drifted out of step with what was actually happening. Asked
    /// for in one place, from the thing that knows, it cannot.
    /// </para>
    /// </summary>
    private void UpdatePlayIcon()
    {
        var playing = _viewModel.Player.IsPlaying;

        // Segoe Fluent Icons: pause while it plays, play while it does not.
        PlayIcon.Glyph = playing ? "\uE769" : "\uE768";

        ToolTipService.SetToolTip(PlayButton, playing ? "Pause" : "Play");
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(PlayButton, playing ? "Pause" : "Play");
    }

    private void PlayParagraph(ParagraphView paragraph)
    {
        TranscriptList.SelectedItem = paragraph;

        // Said rather than done silently. Clicking a line and getting nothing is the failure
        // this whole feature exists to avoid.
        if (!_viewModel.Player.HasAudio)
        {
            StatusText.Text = "No audio is loaded for this transcript, so there is nothing to play.";
            return;
        }

        if (ClicksMustWait(paragraph))
        {
            return;
        }

        Seek(paragraph.StartSeconds, play: true);
    }

    /// <summary>
    /// Renames a speaker, asking how far the change should reach.
    /// <para>
    /// The scope is the question, not an afterthought. Diarization splits one person into two
    /// often enough that "this part is also Kim" has to be possible, and having named someone
    /// once, naming the rest of what they said has to be one action rather than thirty.
    /// </para>
    /// </summary>
    private async void OnRenameSpeaker(object sender, RoutedEventArgs e)
    {
        if (sender is not FrameworkElement { DataContext: ParagraphView paragraph })
        {
            return;
        }

        var input = new TextBox
        {
            Text = paragraph.Speaker,
            PlaceholderText = "Name",
            SelectionStart = 0,
            SelectionLength = paragraph.Speaker.Length,
        };

        // Three scopes, so radio buttons rather than three verbs across the bottom of the
        // dialog. The buttons said "Rename everywhere" and "This part only", which read as
        // opposites and hid the fact that the interesting case is neither.
        // Renaming works from the moment labels appear, and the name survives every rebuild of
        // the running transcript. Comparing voices is the exception: it needs the finished
        // transcript, so while one is being made it is left out rather than offered and refused.
        var choices = new List<string>
        {
            "This part only",
            $"Every part labelled {paragraph.Speaker}",
        };

        if (!_viewModel.IsBusy)
        {
            choices.Add("This part and others that sound like them");
        }

        var scope = new RadioButtons
        {
            Header = "Apply to",
            SelectedIndex = 0,
            ItemsSource = choices,
        };

        var dialog = new ContentDialog
        {
            XamlRoot = Content.XamlRoot,
            Title = $"Rename {paragraph.Speaker}",
            Content = new StackPanel
            {
                Spacing = 12,
                Children =
                {
                    input,
                    scope,
                    new TextBlock
                    {
                        Text = _viewModel.IsBusy
                            ? "Use \u201cevery part\u201d when two labels turn out to be one person. "
                                + "The name sticks as the transcript fills in. Comparing voices, for "
                                + "when one label turns out to be two, is offered once it is finished."
                            : "Use \u201cevery part\u201d when two labels turn out to be one person, "
                                + "and \u201cothers that sound like them\u201d when one label turns out to "
                                + "be two \u2014 that compares the voices and moves only the matching parts.",
                        TextWrapping = TextWrapping.Wrap,
                        Opacity = 0.8,
                        Style = (Style)Application.Current.Resources["CaptionTextBlockStyle"],
                    },
                },
            },
            PrimaryButtonText = "Rename",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };

        var choice = await dialog.ShowAsync();
        if (choice != ContentDialogResult.Primary || input.Text.Trim().Length == 0)
        {
            return;
        }

        switch (scope.SelectedIndex)
        {
            case 1:
                _viewModel.RenameSpeaker(
                    paragraph.StartSeconds,
                    paragraph.EndSeconds,
                    paragraph.Speaker,
                    input.Text,
                    everywhere: true);
                break;

            case 2:
                await _viewModel.RenameSpeakerByVoiceAsync(
                    paragraph.StartSeconds,
                    paragraph.EndSeconds,
                    paragraph.Speaker,
                    input.Text);
                break;

            default:
                _viewModel.RenameSpeaker(
                    paragraph.StartSeconds,
                    paragraph.EndSeconds,
                    paragraph.Speaker,
                    input.Text,
                    everywhere: false);
                break;
        }
    }

    /// <summary>Opens a saved transcript, reporting a bad file rather than throwing at the user.</summary>
    private void OpenArchive(string path)
    {
        try
        {
            _viewModel.OpenArchive(path);
        }
        catch (Exception exception)
        {
            StatusText.Text = $"Could not open that transcript: {exception.Message}";
        }
    }

    /// <summary>
    /// Whether clicking this paragraph should wait, said out loud when it should.
    /// <para>
    /// Before a stretch is timed, a click there follows the transcriber's drifting stamps —
    /// up to a minute away on a long recording, or past the end of the audio entirely, which
    /// reads as the click doing nothing. The grey ink already says which stretches wait; this
    /// says it to whoever clicks anyway.
    /// </para>
    /// </summary>
    private bool ClicksMustWait(ParagraphView paragraph)
    {
        if (_viewModel.IsBusy
            && paragraph.Segments.Count > 0
            && !_viewModel.IsTimed(paragraph.Segments[0]))
        {
            StatusText.Text = "That part isn't timed yet — the grey lines gain their "
                + "clicks as timing reaches them.";
            return true;
        }

        return false;
    }

    private void OnParagraphClick(object sender, ItemClickEventArgs e)
    {
        if (e.ClickedItem is ParagraphView paragraph)
        {
            PlayParagraph(paragraph);
        }
    }

    /// <summary>
    /// Moves both views at once. The transcript and the recording are the same thing seen two
    /// ways, so a position set from either has to land in both.
    /// </summary>
    private void Seek(double seconds, bool play)
    {
        _position = seconds;
        MovePlayhead(seconds);
        HighlightAt(seconds);

        if (play)
        {
            StartPlayback(seconds);
        }
    }

    /// <summary>
    /// Selects the paragraph covering a position. Brought into view when someone moved there
    /// themselves; while playback carries on, the word does the following instead (see
    /// <see cref="KeepPlayingWordInView"/>), and only for as long as the reader lets it.
    /// </summary>
    private void HighlightAt(double seconds, bool bringIntoView = true)
    {
        var playing = _paragraphs.FirstOrDefault(p => p.Contains(seconds))
            ?? _paragraphs.LastOrDefault(p => p.StartSeconds <= seconds);

        if (playing is not null && !ReferenceEquals(TranscriptList.SelectedItem, playing))
        {
            TranscriptList.SelectedItem = playing;

            if (bringIntoView)
            {
                TranscriptList.ScrollIntoView(playing);
            }
        }
    }

    private void OnPlayPause(object sender, RoutedEventArgs e)
    {
        if (!_viewModel.Player.HasAudio)
        {
            StatusText.Text = "No audio is loaded for this transcript, so there is nothing to play.";
            return;
        }

        if (_viewModel.Player.IsPlaying)
        {
            _viewModel.Player.Stop();
            UpdatePlayIcon();
            return;
        }

        Seek(_position, play: true);
    }

    private void OnPlaybackFailed(string message) =>
        _dispatcher.TryEnqueue(() =>
        {
            StatusText.Text = message;
            UpdatePlayIcon();
        });

    /// <summary>
    /// Narrows the list to paragraphs containing the search text. Filtering rather than
    /// highlighting in place, because the thing people do with a transcript is find the moment
    /// something was said and then listen to it, and every row keeps its timestamp.
    /// </summary>
    private void OnSearchChanged(object sender, TextChangedEventArgs e) => ApplySearch();

    /// <summary>
    /// Marks the search term wherever it appears, as each row is realised.
    /// <para>
    /// Done here rather than by rebuilding the text because a list only realises what is on
    /// screen, so a transcript of any length costs the same. Highlighting is worth having on top
    /// of the filter: the filter says which paragraphs matched, and this says where in them,
    /// which is the part you actually want to read.
    /// </para>
    /// </summary>
    private void OnContainerContentChanging(ListViewBase sender, ContainerContentChangingEventArgs args)
    {
        if (args.InRecycleQueue)
        {
            if (args.Item is ParagraphView recycled)
            {
                _realised.Remove(recycled);
            }

            return;
        }

        if (args.ItemContainer?.ContentTemplateRoot is not FrameworkElement root)
        {
            return;
        }

        if (FindBodyText(root) is not { } body)
        {
            return;
        }

        if (args.Item is ParagraphView paragraph)
        {
            _realised.Add(paragraph);
            FillWithWords(body, paragraph);
            HighlightMatches(body, paragraph);
            PaintSpeaker(root, paragraph);
            return;
        }

        HighlightMatches(body);
    }

    /// <summary>Speakers in the order they first speak, for their colours.</summary>
    private readonly Dictionary<string, int> _speakerOrder = new(StringComparer.Ordinal);

    // The Mac's eight hues, one per voice Nemotron can tell apart, chosen to stay distinct from
    // each other and readable on both backgrounds; dark mode takes the lighter set.
    private static readonly uint[] LightSpeakerColors =
        [0x2563EB, 0xC2410C, 0x047857, 0x7C3AED, 0xBE185D, 0xA16207, 0x0E7490, 0x4D7C0F];

    private static readonly uint[] DarkSpeakerColors =
        [0x7AA7FF, 0xFF9466, 0x4FD1A5, 0xB99AFB, 0xF57CB8, 0xF2BE4A, 0x5FCDE4, 0xA9CF4B];

    /// <summary>
    /// Orders the speakers by when each first speaks, so a colour belongs to a voice from the
    /// top of the transcript down and a rename keeps it. Recoloured on screen only when the
    /// order actually changed — a label arriving mid-run, or two merged into one.
    /// </summary>
    private void OrderSpeakers()
    {
        var order = new List<string>();

        foreach (var paragraph in _paragraphs)
        {
            if (paragraph.Speaker.Length > 0 && !order.Contains(paragraph.Speaker))
            {
                order.Add(paragraph.Speaker);
            }
        }

        if (order.Count == _speakerOrder.Count && order.Select((name, i) => _speakerOrder.GetValueOrDefault(name, -1) == i).All(same => same))
        {
            return;
        }

        _speakerOrder.Clear();

        for (var i = 0; i < order.Count; i++)
        {
            _speakerOrder[order[i]] = i;
        }

        PaintRealisedSpeakers();
    }

    private void PaintRealisedSpeakers()
    {
        foreach (var paragraph in _realised.ToList())
        {
            if (TranscriptList.ContainerFromItem(paragraph) is ContentControl { ContentTemplateRoot: FrameworkElement root })
            {
                PaintSpeaker(root, paragraph);
            }
        }
    }

    private void PaintSpeaker(DependencyObject root, ParagraphView paragraph)
    {
        if (FindTagged<HyperlinkButton>(root, "speaker") is { } name && paragraph.Speaker.Length > 0)
        {
            name.Foreground = SpeakerBrush(paragraph.Speaker);
        }
    }

    private SolidColorBrush SpeakerBrush(string speaker)
    {
        var index = _speakerOrder.TryGetValue(speaker, out var known) ? known : _speakerOrder.Count;
        var palette = TranscriptList.ActualTheme == ElementTheme.Dark ? DarkSpeakerColors : LightSpeakerColors;
        var rgb = palette[index % palette.Length];

        return new SolidColorBrush(Windows.UI.Color.FromArgb(255, (byte)(rgb >> 16), (byte)(rgb >> 8), (byte)rgb));
    }

    private static T? FindTagged<T>(DependencyObject element, string tag)
        where T : FrameworkElement
    {
        if (element is T found && Equals(found.Tag, tag))
        {
            return found;
        }

        for (var i = 0; i < VisualTreeHelper.GetChildrenCount(element); i++)
        {
            if (FindTagged<T>(VisualTreeHelper.GetChild(element, i), tag) is { } inner)
            {
                return inner;
            }
        }

        return null;
    }

    /// <summary>
    /// Lays the paragraph out one word at a time, each one clickable.
    /// <para>
    /// The reason a paragraph is not simply bound to its text. Clicking a line already seeks to
    /// where the line began, which on a paragraph of forty words means seeking as much as twenty
    /// seconds before the part being pointed at. Every word carries its own time instead.
    /// </para>
    /// <para>
    /// Built here rather than in the template because it is per-item work on a virtualised list:
    /// only the paragraphs actually on screen are ever laid out this way.
    /// </para>
    /// </summary>
    private void FillWithWords(TextBlock body, ParagraphView paragraph)
    {
        ListenForClicks(body);
        body.Inlines.Clear();

        var words = _viewModel.WordsIn(paragraph.Segments);

        if (words.Count == 0)
        {
            // No recording to seek in — a transcript can still be read.
            body.Text = paragraph.Text;
            return;
        }

        var spans = new List<SpokenWord>(words.Count);
        var offset = 0;
        var wordAt = 0;

        // Words are built a segment at a time so the clickable boundary is visible: during a
        // run, a segment whose words have been measured draws in ink and takes clicks, and one
        // still waiting for the scan draws grey and takes none. The same rule the status line
        // states — "clickable through, grey lines follow" — drawn where the reader is looking.
        foreach (var segment in paragraph.Segments)
        {
            var own = _viewModel.WordsIn([segment]);
            var timed = !_viewModel.IsBusy || _viewModel.IsTimed(segment);

            for (var i = 0; i < own.Count; i++)
            {
                // Plain runs, not links. A link takes the press for itself, so a drag that
                // starts on a word — which is where every drag starts — never selected
                // anything. The click a link gave is found from the release instead.
                body.Inlines.Add(new Run
                {
                    Text = own[i].Text,
                    Foreground = timed
                        ? TextBrush(body)
                        : (Brush)Application.Current.Resources["TextFillColorSecondaryBrush"],
                });

                spans.Add(new SpokenWord(
                    own[i].StartSeconds, own[i].EndSeconds, offset, own[i].Text.Length, own[i].Text, timed));
                offset += own[i].Text.Length;
                wordAt++;

                if (wordAt < words.Count)
                {
                    body.Inlines.Add(new Run { Text = " " });
                    offset++;
                }
            }
        }

        // Checked against the text the block actually ended up with. The offsets above are
        // counted while building, which assumes the laid-out text is exactly the words joined by
        // single spaces; if that assumption is ever wrong, every marker lands on the wrong
        // characters and nothing says so. Where the text can be read back, the words are found
        // in it instead.
        var laid = body.Text;

        if (!string.IsNullOrEmpty(laid))
        {
            var cursor = 0;

            for (var i = 0; i < spans.Count; i++)
            {
                var found = laid.IndexOf(spans[i].Text, cursor, StringComparison.Ordinal);
                if (found < 0)
                {
                    break;
                }

                spans[i] = spans[i] with { Offset = found };
                cursor = found + spans[i].Text.Length;
            }
        }

        _spokenWords[paragraph] = spans;
    }

    /// <summary>Where one word sits, both in the recording and in the laid-out text.</summary>
    /// <param name="Timed">Whether a click on it may seek: its words have been measured.</param>
    private sealed record SpokenWord(double From, double To, int Offset, int Length, string Text, bool Timed = true);

    private readonly Dictionary<ParagraphView, IReadOnlyList<SpokenWord>> _spokenWords = [];

    /// <summary>Bodies already listening, so a recycled row is not given its handlers twice.</summary>
    private readonly HashSet<TextBlock> _listening = [];

    /// <summary>Where the press began, for the body being pressed; null when none is.</summary>
    private Windows.Foundation.Point? _pressedAt;

    /// <summary>Where the last right-button press landed, and on which body.</summary>
    private (TextBlock Body, Windows.Foundation.Point At)? _menuAt;

    /// <summary>The body holding the latest selection, which the Copy button serves.</summary>
    private TextBlock? _selecting;

    /// <summary>
    /// Gives a paragraph's text its click and its selection, both from the same pointer.
    /// <para>
    /// Registered for handled events too: a selectable block marks its own presses handled to
    /// start a selection, and an ordinary handler would never hear them.
    /// </para>
    /// </summary>
    private void ListenForClicks(TextBlock body)
    {
        if (!_listening.Add(body))
        {
            return;
        }

        body.AddHandler(
            UIElement.PointerPressedEvent,
            new PointerEventHandler((_, e) =>
            {
                var press = e.GetCurrentPoint(body);
                _pressedAt = press.Properties.IsLeftButtonPressed ? press.Position : null;
                _menuAt = press.Properties.IsRightButtonPressed ? (body, press.Position) : null;

                // A press anywhere else in the transcript lets go of the last selection. The
                // block that held it stops drawing its highlight once another takes focus but
                // keeps the selection itself, and Copy would then copy text nobody can see.
                if (_selecting is { } previous && !ReferenceEquals(previous, body))
                {
                    previous.Select(previous.ContentStart, previous.ContentStart);
                    _selecting = null;
                }
            }),
            handledEventsToo: true);

        body.AddHandler(
            UIElement.PointerReleasedEvent,
            new PointerEventHandler((_, e) => OnBodyReleased(body, e)),
            handledEventsToo: true);

        // The block's own menu replaced, not intercepted: a selectable block opens its Copy and
        // Select All menu itself, before ContextRequested reaches anyone. The menu is filled as
        // it opens, since what it offers depends on where it was asked for.
        var menu = new MenuFlyout();
        menu.Opening += (_, _) => FillCorrectionMenu(menu, body);
        body.ContextFlyout = menu;
    }

    /// <summary>
    /// Right-click a word, or a selection, to correct it — here or everywhere, the same two
    /// reaches a speaker's name has. A left click is already taken: it plays the word. The
    /// block's own Copy moves into this menu, since one control has one menu.
    /// </summary>
    private void FillCorrectionMenu(MenuFlyout menu, TextBlock body)
    {
        menu.Items.Clear();

        var text = body.Text ?? string.Empty;
        var (low, high) = SelectedRange(body);

        // From the keyboard there is no point, and the selection is all there is to go on.
        Windows.Foundation.Point? point = _menuAt is { } at && ReferenceEquals(at.Body, body) ? at.At : null;
        _menuAt = null;
        var clicked = point is { } p ? CharacterAt(body, p) : null;

        // On the selection means the selection; anywhere else means the word clicked.
        var found = high > low && (clicked is null || (clicked >= low && clicked <= high))
            ? WordCorrections.WordsAround(text, low, high)
            : clicked is { } index
                ? WordCorrections.WordsAround(text, index, index)
                : null;

        if (found is var (start, words) && body.DataContext is ParagraphView paragraph)
        {
            var seconds = _spokenWords.TryGetValue(paragraph, out var spans)
                && spans.FirstOrDefault(w => start >= w.Offset && start < w.Offset + w.Length) is { } word
                    ? word.From
                    : paragraph.StartSeconds
                        + ((paragraph.EndSeconds - paragraph.StartSeconds) * start / Math.Max(1, text.Length));

            var shown = words.Length > 40 ? $"{words[..39]}…" : words;
            var places = _viewModel.PlacesOf(words);

            var here = new MenuFlyoutItem { Text = $"Correct “{shown}” here…" };
            var everywhere = new MenuFlyoutItem
            {
                Text = places == 1
                    ? $"Correct “{shown}” everywhere…"
                    : $"Correct “{shown}” everywhere ({places} places)…",
            };

            here.Click += async (_, _) => await AskForCorrection(words, everywhere: false, seconds);
            everywhere.Click += async (_, _) => await AskForCorrection(words, everywhere: true, seconds);

            menu.Items.Add(here);
            menu.Items.Add(everywhere);
            menu.Items.Add(new MenuFlyoutSeparator());
        }

        var copy = new MenuFlyoutItem
        {
            Text = "Copy",
            Icon = new FontIcon { Glyph = "" },
            IsEnabled = high > low,
        };
        var selected = body.SelectedText;
        copy.Click += (_, _) =>
        {
            var package = new Windows.ApplicationModel.DataTransfer.DataPackage();
            package.SetText(selected);
            Windows.ApplicationModel.DataTransfer.Clipboard.SetContent(package);
        };
        menu.Items.Add(copy);
    }

    /// <summary>
    /// The selection as character indexes into the block's text. Measured by selecting from the
    /// start to each end and counting, as <see cref="WordAt(TextBlock, ParagraphView)"/> does,
    /// because a text pointer's offset counts the runs' boundaries as well as their letters.
    /// </summary>
    private static (int Low, int High) SelectedRange(TextBlock body)
    {
        if (string.IsNullOrEmpty(body.SelectedText) || body.SelectionStart is not { } from || body.SelectionEnd is not { } to)
        {
            return (0, 0);
        }

        body.Select(body.ContentStart, from);
        var low = body.SelectedText.Length;
        body.Select(body.ContentStart, to);
        var high = body.SelectedText.Length;
        body.Select(from, to);

        return (Math.Min(low, high), Math.Max(low, high));
    }

    /// <summary>
    /// The character under a point. A right-click does not move the caret the way a left click
    /// does, so it is found from where each character is drawn. Asked once per menu, so a pass
    /// over a paragraph's characters costs nothing anyone could notice.
    /// </summary>
    private static int? CharacterAt(TextBlock body, Windows.Foundation.Point point)
    {
        var offset = 0;
        int? found = null;

        foreach (var run in body.Inlines.OfType<Run>())
        {
            var length = run.Text?.Length ?? 0;

            for (var k = 0; k < length; k++)
            {
                // The rect is the caret's, as wide as a line and no wider, so a character is
                // the last one on the clicked line that starts at or before the pointer.
                var rect = run.ContentStart.GetPositionAtOffset(k, LogicalDirection.Forward).GetCharacterRect(LogicalDirection.Forward);

                if (point.Y >= rect.Top && point.Y <= rect.Bottom && rect.Left <= point.X)
                {
                    found = offset + k;
                }
            }

            offset += length;
        }

        return found;
    }

    private async Task AskForCorrection(string words, bool everywhere, double seconds)
    {
        var input = new TextBox { Text = words, SelectionStart = 0, SelectionLength = words.Length };

        var dialog = new ContentDialog
        {
            XamlRoot = Content.XamlRoot,
            Title = everywhere ? "Correct everywhere" : "Correct",
            Content = new StackPanel
            {
                Spacing = 12,
                Children =
                {
                    new TextBlock { Text = $"What should “{words}” say?", TextWrapping = TextWrapping.Wrap },
                    input,
                },
            },
            PrimaryButtonText = "Correct",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };

        if (await dialog.ShowAsync() == ContentDialogResult.Primary && !string.IsNullOrWhiteSpace(input.Text))
        {
            _viewModel.CorrectWords(words, input.Text.Trim(), everywhere, seconds);
        }
    }

    /// <summary>
    /// A click, as opposed to a drag: the release that ends a press which barely moved and
    /// left nothing selected plays the word under it. A drag selects and plays nothing — a
    /// click hears the word, a drag copies it, and neither does the other's job. The rule the
    /// Mac window arrived at first.
    /// </summary>
    private void OnBodyReleased(TextBlock body, PointerRoutedEventArgs e)
    {
        if (_pressedAt is not { } from)
        {
            return;
        }

        _pressedAt = null;
        var to = e.GetCurrentPoint(body).Position;

        if (!string.IsNullOrEmpty(body.SelectedText))
        {
            // One selection at a time, as in any reader; the press already let go of any
            // other paragraph's.
            _selecting = body;
            return;
        }

        // A click collapses this block's own selection, so it no longer has one to copy.
        if (ReferenceEquals(_selecting, body))
        {
            _selecting = null;
        }

        if (Math.Abs(to.X - from.X) + Math.Abs(to.Y - from.Y) > 4
            || body.DataContext is not ParagraphView paragraph)
        {
            return;
        }

        if (!_viewModel.Player.HasAudio)
        {
            StatusText.Text = "No audio is loaded for this transcript, so there is nothing to play.";
            return;
        }

        if (WordAt(body, paragraph) is not { } word)
        {
            // Between words or past the last one: the paragraph, as a click on its row does.
            PlayParagraph(paragraph);
            return;
        }

        if (!word.Timed)
        {
            ClicksMustWait(paragraph);
            return;
        }

        // A little before the word, not exactly on it. Seeking to the instant a word begins
        // starts playback inside its first consonant, which sounds like a miss however
        // accurate the timing was — the ear needs a moment of run-up to hear a word whole.
        TranscriptList.SelectedItem = paragraph;
        Seek(Math.Max(0, word.From - RunUpSeconds), play: true);
    }

    /// <summary>
    /// The word a click landed on. A click in selectable text leaves the selection collapsed
    /// where it landed; selecting from the start of the text to there and measuring what was
    /// selected turns that position into a character index without depending on how the text
    /// is broken into runs. The selection is collapsed again before anything draws.
    /// </summary>
    private SpokenWord? WordAt(TextBlock body, ParagraphView paragraph)
    {
        if (!_spokenWords.TryGetValue(paragraph, out var words) || words.Count == 0)
        {
            return null;
        }

        var caret = body.SelectionStart;
        if (caret is null)
        {
            return null;
        }

        body.Select(body.ContentStart, caret);
        var index = body.SelectedText.Length;
        body.Select(caret, caret);

        // The word containing the click, or the one just before it when the click fell on the
        // space after a word: a click in a word's trailing space is still aimed at that word.
        SpokenWord? found = null;

        foreach (var word in words)
        {
            if (word.Offset > index)
            {
                break;
            }

            found = word;
        }

        return found is not null && index <= found.Offset + found.Length + 1 ? found : null;
    }

    /// <summary>
    /// How far before a word to start playing it. Enough to hear the word begin rather than
    /// arriving in the middle of it.
    /// </summary>
    private const double RunUpSeconds = 0.12;

    /// <summary>Redraws the paragraphs on screen in the colours of the theme now in force.</summary>
    private void OnThemeChanged(FrameworkElement sender, object args)
    {
        foreach (var paragraph in _realised.ToList())
        {
            if (TranscriptList.ContainerFromItem(paragraph) is ContentControl container
                && container.ContentTemplateRoot is FrameworkElement root
                && FindBodyText(root) is { } body)
            {
                FillWithWords(body, paragraph);
                HighlightMatches(body, paragraph);
                PaintSpeaker(root, paragraph);
            }
        }
    }

    /// <summary>
    /// The colour a word should be, asked of the theme rather than copied off the block.
    /// <para>
    /// A hyperlink does not inherit the surrounding text colour — left alone it is accent blue —
    /// so one has to be given. Taking the block's own brush looks like the careful answer and is
    /// not: it is read while the row is being built, which during a transcription happens over
    /// and over as segments arrive, and whatever it returns is then frozen onto every word in
    /// that row. Read at the wrong moment it hands near-black ink to a near-black page, and the
    /// paragraph simply is not there. The timestamps beside it stay visible because nothing was
    /// ever copied onto them.
    /// </para>
    /// <para>
    /// Asking the theme for the same resource the block's own style uses gives an answer that is
    /// right for the theme in force, whenever it is asked.
    /// </para>
    /// </summary>
    private static Brush? TextBrush(TextBlock body) =>
        Application.Current.Resources.TryGetValue("TextFillColorPrimaryBrush", out var brush)
            ? brush as Brush
            : body.Foreground;

    /// <summary>The paragraph's own text, found by its tag rather than by position in the tree.</summary>
    private static TextBlock? FindBodyText(DependencyObject element)
    {
        if (element is TextBlock { Tag: "body" } tagged)
        {
            return tagged;
        }

        var children = VisualTreeHelper.GetChildrenCount(element);

        for (var i = 0; i < children; i++)
        {
            if (FindBodyText(VisualTreeHelper.GetChild(element, i)) is { } found)
            {
                return found;
            }
        }

        return null;
    }

    private void HighlightMatches(TextBlock body) => HighlightMatches(body, null);

    /// <summary>
    /// Marks what the reader is looking for and what they are hearing, in one pass.
    /// <para>
    /// Both at once because the highlighters are a single collection on the text block: applying
    /// one by clearing the collection would take the other away with it.
    /// </para>
    /// </summary>
    private void HighlightMatches(TextBlock body, ParagraphView? paragraph)
    {
        body.TextHighlighters.Clear();

        var query = SearchBox.Text.Trim();

        if (query.Length > 0)
        {
            var found = new TextHighlighter
            {
                Background = HighlightBackground,
                Foreground = HighlightForeground,
            };

            var text = body.Text;
            var at = text.IndexOf(query, StringComparison.OrdinalIgnoreCase);

            while (at >= 0)
            {
                found.Ranges.Add(new TextRange { StartIndex = at, Length = query.Length });
                at = text.IndexOf(query, at + query.Length, StringComparison.OrdinalIgnoreCase);
            }

            if (found.Ranges.Count > 0)
            {
                body.TextHighlighters.Add(found);
            }
        }

        // The word being said right now. This is what word timings are actually for: a number
        // that is right to a twentieth of a second is invisible until something moves with the
        // audio, and then it is the difference between a transcript and a place in a recording.
        // Nothing is lit in a paragraph the playhead has left. Without this the paragraph being
        // cleared lights up instead: every word in it has started by then, and "the last word to
        // have started" happily returns the final one, so the pass meant to put the marker out
        // was the thing keeping it on.
        //
        // Within the paragraph, the word covering this instant when there is one, and otherwise
        // the last to have started. Measured words do not touch — the quiet between them belongs
        // to neither — so containment alone leaves the marker holding nothing several times a
        // second, while starting alone skips ahead wherever two segments of a paragraph overlap
        // in time, which they do.
        if (paragraph is not null
            && paragraph.Contains(_position)
            && _viewModel.Player.IsPlaying
            && _spokenWords.TryGetValue(paragraph, out var spans)
            && (spans.FirstOrDefault(w => _position >= w.From && _position < w.To)
                ?? spans.LastOrDefault(w => _position >= w.From)) is { } speaking)
        {
            body.TextHighlighters.Add(new TextHighlighter
            {
                Background = SpokenBackground,
                Foreground = SpokenForeground,
                Ranges = { new TextRange { StartIndex = speaking.Offset, Length = speaking.Length } },
            });
        }
    }

    /// <summary>
    /// Which paragraph is being spoken now.
    /// <para>
    /// Not simply the first one covering the instant. Segments are placed by measuring where
    /// their words are, so two can cover the same moment and one can sit wholly inside another —
    /// on a podcast, twelve did. Taking the first leaves the nested one unable to ever light,
    /// and lights its neighbour instead.
    /// </para>
    /// <para>
    /// A paragraph with a word actually covering the instant wins, because that is the question
    /// being asked. Failing that, the last one to have begun: between two that overlap, the one
    /// that started more recently is the one being spoken.
    /// </para>
    /// </summary>
    private ParagraphView? Playing(double seconds)
    {
        ParagraphView? covering = null;
        ParagraphView? latest = null;

        foreach (var paragraph in _paragraphs)
        {
            // A word covering this instant settles it, whether or not the paragraph's own bounds
            // reach that far. They often do not: a segment's end is pulled back to where the next
            // one begins so that no two claim the same moment, while its last words were found by
            // searching a little past that and are still being spoken there. Asking the bounds
            // first hands that second to the following paragraph and leaves the words that are
            // actually sounding unlit.
            if (covering is null
                && _spokenWords.TryGetValue(paragraph, out var spans)
                && spans.Any(w => seconds >= w.From && seconds < w.To))
            {
                covering = paragraph;
            }

            if (paragraph.Contains(seconds) && (latest is null || paragraph.StartSeconds >= latest.StartSeconds))
            {
                latest = paragraph;
            }
        }

        return covering ?? latest;
    }

    /// <summary>
    /// Which word of a paragraph is being said, or the last one to have started.
    /// <para>
    /// The same rule <see cref="HighlightMatches(TextBlock, ParagraphView?)"/> paints by, kept
    /// here so that the decision to repaint and the decision of what to paint cannot drift apart.
    /// Answering with an index rather than the word itself is what lets a repaint be skipped when
    /// nothing has moved.
    /// </para>
    /// </summary>
    private static int WordAt(IReadOnlyList<SpokenWord> spans, double position)
    {
        var covering = -1;
        var started = -1;

        for (var i = 0; i < spans.Count; i++)
        {
            // Whichever began most recently, not whichever comes last in the paragraph. The two
            // are the same only while the words are in the order they were said, and a paragraph
            // holding an interjection is not: "…how they secure AI agents, Of course, that's
            // hugely topical. Or they're talking about…" reads in one order and was spoken in
            // another. Taking the last match in reading order then jumps the marker to the end of
            // the paragraph and leaves it there.
            if (position >= spans[i].From && position < spans[i].To)
            {
                if (covering < 0 || spans[i].From > spans[covering].From)
                {
                    covering = i;
                }
            }
            else if (position >= spans[i].From && (started < 0 || spans[i].From > spans[started].From))
            {
                started = i;
            }
        }

        return covering >= 0 ? covering : started;
    }

    /// <summary>
    /// Repaints so the marker follows the sound.
    /// <para>
    /// Only when the answer has changed, which is a few times a second rather than twenty.
    /// </para>
    /// </summary>
    private void FollowSpokenWord()
    {
        var paragraph = Playing(_position);

        var marked = paragraph is not null && _spokenWords.TryGetValue(paragraph, out var spans)
            ? WordAt(spans, _position)
            : -1;

        if (ReferenceEquals(paragraph, _lit) && marked == _markedWord)
        {
            return;
        }

        _lit = paragraph;
        _markedWord = marked;

        // Every paragraph on screen, not just the one being played and the one just left.
        // Tracking which paragraph needs clearing has now been wrong twice — first by never
        // repainting the one left behind, then by repainting it with a rule that lit it again —
        // and there are only ever a dozen or so realised at once. Repainting all of them cannot
        // leave a marker behind anywhere.
        foreach (var visible in _realised.ToList())
        {
            if (TranscriptList.ContainerFromItem(visible) is ContentControl container
                && container.ContentTemplateRoot is FrameworkElement root
                && FindBodyText(root) is { } body)
            {
                HighlightMatches(body, visible);
            }
            else
            {
                _realised.Remove(visible);
            }
        }
    }

    /// <summary>
    /// Starts or stops the working glow, from the same rule the Mac window uses: models busy
    /// over loaded audio, or the microphone being prepared. Recording itself gets no glow —
    /// the red banner owns that state, and two ornaments saying different things is worse
    /// than one.
    /// </summary>
    private void UpdateGlow()
    {
        var working = (_viewModel.IsBusy && _viewModel.Player.HasAudio) || _viewModel.IsPreparing;

        if (working && _glowTimer is null && AiGlowHost.Visibility != Visibility.Visible)
        {
            BuildGlow();
            FitGlow();
            AiGlowHost.Visibility = Visibility.Visible;
            PaintGlow(0.5);

            // A person who has turned animations off system-wide gets the still rings: the
            // information (something is working) without the motion they opted out of.
            if (!new Windows.UI.ViewManagement.UISettings().AnimationsEnabled)
            {
                return;
            }

            // Fifteen frames a second, the cadence the Mac settled on: at thirty the ornament
            // was measurably competing with the work it announced.
            _glowTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(66) };
            _glowTimer.Tick += (_, _) => TurnGlow();
            _glowTimer.Start();
        }
        else if (!working && AiGlowHost.Visibility == Visibility.Visible)
        {
            _glowTimer?.Stop();
            _glowTimer = null;
            AiGlowHost.Visibility = Visibility.Collapsed;
        }
    }

    /// <summary>How far the halo reaches outward from the ring, in pixels.</summary>
    private const int GlowReach = 10;

    private sealed record GlowStroke(Border Border, RotateTransform Spin, ScaleTransform Fit, int Distance);

    private readonly List<GlowStroke> _glowStrokes = [];

    /// <summary>
    /// The ring and its halo, one stroke per pixel of reach. Each stroke is its own Border
    /// with the shared conic as brush, so the halo's falloff can be set per pixel — the
    /// only way to a smooth glow without a blur effect. Built once, on first need.
    /// </summary>
    private void BuildGlow()
    {
        if (_glowStrokes.Count > 0)
        {
            return;
        }

        var disc = ConicDisc();

        Add(distance: 0, thickness: 2);
        for (var distance = 1; distance <= GlowReach; distance++)
        {
            Add(distance, thickness: 1);
        }

        void Add(int distance, double thickness)
        {
            var spin = new RotateTransform { CenterX = 0.5, CenterY = 0.5 };
            var fit = new ScaleTransform { CenterX = 0.5, CenterY = 0.5, ScaleX = 4, ScaleY = 4 };

            // Turned first, in the disc's own square space, then fitted (see FitGlow):
            // rotating after the stretch to the box made the sweep race across the short
            // sides and crawl along the long ones, with every stroke's seams somewhere else.
            var group = new TransformGroup();
            group.Children.Add(spin);
            group.Children.Add(fit);

            var border = new Border
            {
                Margin = new Thickness(-distance),
                BorderThickness = new Thickness(thickness),
                CornerRadius = new CornerRadius(8 + distance),
                IsHitTestVisible = false,
                BorderBrush = new ImageBrush
                {
                    ImageSource = disc,
                    Stretch = Stretch.Fill,
                    RelativeTransform = group,
                },
            };
            border.SizeChanged += (_, _) => FitGlow();

            AiGlowHost.Children.Add(border);
            _glowStrokes.Add(new GlowStroke(border, spin, fit, distance));
        }
    }

    /// <summary>
    /// Makes the square conic a true circle in pixels on each stroke, big enough to cover the
    /// stroke's corners at every angle. A brush is stretched to its box, so a wide box would
    /// squash the disc into an ellipse and turn the sweep uneven; the fit scale undoes the
    /// box's own aspect. The strokes share one centre and one angle, so once each is round
    /// their colour seams line up.
    /// </summary>
    private void FitGlow()
    {
        foreach (var stroke in _glowStrokes)
        {
            var width = stroke.Border.ActualWidth;
            var height = stroke.Border.ActualHeight;
            if (width <= 0 || height <= 0)
            {
                continue;
            }

            // Diameter of four times the long side: covers the half-diagonal with room.
            var side = Math.Max(width, height) * 4;
            stroke.Fit.ScaleX = side / width;
            stroke.Fit.ScaleY = side / height;
        }
    }

    /// <summary>
    /// One step: the conic turns on every stroke together, and the halo breathes — a slow
    /// swell and fade that is meant to be seen, not sensed. The ring itself holds steady so
    /// the boundary never softens.
    /// </summary>
    private void TurnGlow()
    {
        _glowTicks++;

        var angle = (_glowTicks * 5) % 360;
        foreach (var stroke in _glowStrokes)
        {
            stroke.Spin.Angle = angle;
        }

        // A breath every two and a half seconds, eased so it lingers at both ends.
        var phase = Math.Sin(_glowTicks * 0.066 * 2 * Math.PI / 2.5);
        PaintGlow(0.5 + (0.5 * phase));
    }

    /// <summary>
    /// Sets the halo's opacity profile for one point in the breath, 0 (exhaled) to 1 (full).
    /// The profile is a Gaussian in distance from the ring; the breath moves both its height
    /// and its width, so the glow swells outward as it brightens rather than merely fading
    /// in place — which is what light from a brightening source does.
    /// </summary>
    private void PaintGlow(double breath)
    {
        var peak = 0.30 + (0.55 * breath);
        var sigma = GlowReach * (0.34 + (0.16 * breath));

        foreach (var stroke in _glowStrokes)
        {
            if (stroke.Distance == 0)
            {
                stroke.Border.Opacity = 0.95;
                continue;
            }

            var d = stroke.Distance / sigma;
            stroke.Border.Opacity = peak * Math.Exp(-d * d);
        }
    }

    /// <summary>
    /// The conic gradient XAML cannot draw, computed pixel by pixel once and shared by the
    /// three strokes as their brush. Each colour holds a solid seventy percent of its third
    /// and blends into the next across the remaining thirty — thirds that read as thirds,
    /// with seams soft enough to glow rather than cut. Blue, purple, red: the palette that
    /// means "the models are thinking" everywhere else.
    /// </summary>
    private static Microsoft.UI.Xaml.Media.Imaging.WriteableBitmap? _conic;

    private static Microsoft.UI.Xaml.Media.Imaging.WriteableBitmap ConicDisc()
    {
        if (_conic is not null)
        {
            return _conic;
        }

        const int side = 512;
        const double centre = side / 2.0;
        const double solid = 0.7;

        (byte R, byte G, byte B)[] colours =
        [
            (0x25, 0x63, 0xEB),
            (0x8B, 0x5C, 0xF6),
            (0xF2, 0x45, 0x6A),
        ];

        var pixels = new byte[side * side * 4];

        for (var y = 0; y < side; y++)
        {
            for (var x = 0; x < side; x++)
            {
                var turn = (Math.Atan2(y - centre, x - centre) + Math.PI) / (2 * Math.PI);
                var position = turn * colours.Length;
                var index = (int)position % colours.Length;
                var next = (index + 1) % colours.Length;
                var within = position - Math.Floor(position);

                // Solid through most of the third; a smoothstep blend across the seam.
                var t = within <= solid ? 0 : (within - solid) / (1 - solid);
                var blend = t * t * (3 - (2 * t));

                var at = ((y * side) + x) * 4;
                pixels[at] = (byte)(colours[index].B + ((colours[next].B - colours[index].B) * blend));
                pixels[at + 1] = (byte)(colours[index].G + ((colours[next].G - colours[index].G) * blend));
                pixels[at + 2] = (byte)(colours[index].R + ((colours[next].R - colours[index].R) * blend));
                pixels[at + 3] = 255;
            }
        }

        var bitmap = new Microsoft.UI.Xaml.Media.Imaging.WriteableBitmap(side, side);

        using (var stream = System.Runtime.InteropServices.WindowsRuntime.WindowsRuntimeBufferExtensions
            .AsStream(bitmap.PixelBuffer))
        {
            stream.Write(pixels, 0, pixels.Length);
        }

        return _conic = bitmap;
    }

    private DispatcherTimer? _glowTimer;
    private long _glowTicks;

    /// <summary>The paragraph currently carrying the spoken-word marker, and which word.</summary>
    private ParagraphView? _lit;

    private int _markedWord = -1;

    /// <summary>The paragraphs the list has actually built containers for.</summary>
    private readonly HashSet<ParagraphView> _realised = [];

    /// <summary>
    /// A literal highlighter pen rather than the accent colour. The accent already means "this
    /// is the paragraph playing", and two different meanings in one colour is worse than a
    /// second colour.
    /// </summary>
    private static readonly SolidColorBrush HighlightBackground =
        new(Windows.UI.Color.FromArgb(255, 0xFF, 0xE1, 0x6A));

    private static readonly SolidColorBrush HighlightForeground =
        new(Windows.UI.Color.FromArgb(255, 0x1A, 0x1A, 0x1A));

    /// <summary>
    /// Behind the word being said. Deliberately faint — this moves several times a second while
    /// the recording plays, and a strong colour flickering through a paragraph is harder to read
    /// than no marker at all. The search colour stays the loud one, because a search result is
    /// something to find rather than something to follow.
    /// </summary>
    private static readonly SolidColorBrush SpokenBackground =
        new(Windows.UI.Color.FromArgb(255, 0xD6, 0xE4, 0xFF));

    /// <summary>
    /// And the text on it. A highlighter sets the paper and not the ink, which works while the
    /// ink is dark: in a dark theme the text is nearly white, and near-white on pale blue is
    /// unreadable exactly where the reader is being asked to look. Both marks now name both
    /// colours, so neither depends on what the rest of the window happens to be doing.
    /// </summary>
    private static readonly SolidColorBrush SpokenForeground =
        new(Windows.UI.Color.FromArgb(255, 0x1A, 0x1A, 0x1A));

    /// <summary>
    /// The empty state is only for an empty transcript, not for a search that found nothing —
    /// "start listening or open a file" is unhelpful advice when the answer is to try another
    /// word. The match count already says that.
    /// </summary>
    /// <summary>
    /// Re-marks rows already on screen, once the list has actually built them.
    /// <para>
    /// Queued rather than run directly. Setting ItemsSource does not realise containers
    /// synchronously, so asking for them on the same tick finds nothing and the marks never
    /// appear — which is exactly how this failed the first time.
    /// </para>
    /// </summary>
    private void QueueHighlightRefresh() =>
        _dispatcher.TryEnqueue(DispatcherQueuePriority.Low, RefreshHighlights);

    private void RefreshHighlights()
    {
        DrawSearchMarks();

        for (var i = 0; i < TranscriptList.Items.Count; i++)
        {
            if (TranscriptList.ContainerFromIndex(i) is FrameworkElement container
                && FindBodyText(container) is { } body)
            {
                HighlightMatches(body);
            }
        }
    }

    /// <summary>Non-overlapping, case-insensitive occurrences of a term in a paragraph.</summary>
    private static int Occurrences(string text, string query)
    {
        if (query.Length == 0)
        {
            return 0;
        }

        var count = 0;
        var at = text.IndexOf(query, StringComparison.OrdinalIgnoreCase);

        while (at >= 0)
        {
            count++;
            at = text.IndexOf(query, at + query.Length, StringComparison.OrdinalIgnoreCase);
        }

        return count;
    }

    private void UpdateEmptyState(int showing)
    {
        var nothingAtAll = _paragraphs.Count == 0 && !_viewModel.IsRecording && !_viewModel.IsBusy;

        EmptyState.Visibility = nothingAtAll ? Visibility.Visible : Visibility.Collapsed;
        SearchBox.IsEnabled = _paragraphs.Count > 0;

        _ = showing;
    }

    private void OnFindAccelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    {
        SearchBox.Focus(FocusState.Programmatic);
        SearchBox.SelectAll();
        args.Handled = true;
    }

    private void OnEscapeAccelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    {
        if (SearchBox.Text.Length > 0)
        {
            SearchBox.Text = string.Empty;
            args.Handled = true;
        }
    }

    /// <summary>
    /// Control and space rather than space alone. The transcript is a list, and a list already
    /// uses space for the thing under the cursor.
    /// </summary>
    private void OnPlayAccelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    {
        OnPlayPause(sender, new RoutedEventArgs());
        args.Handled = true;
    }

    /// <summary>Everything the list shows outside a search, updated in place, never swapped.</summary>
    private readonly System.Collections.ObjectModel.ObservableCollection<ParagraphView> _shown = [];

    private void ApplySearch()
    {
        var query = SearchBox.Text.Trim();

        if (query.Length == 0)
        {
            // The collection is edited to match rather than reassigned: reassigning the
            // ItemsSource rebuilds every container on screen, which reads as a blink.
            for (var i = 0; i < _paragraphs.Count; i++)
            {
                if (i >= _shown.Count)
                {
                    _shown.Add(_paragraphs[i]);
                }
                else if (!ReferenceEquals(_shown[i], _paragraphs[i]))
                {
                    _shown[i] = _paragraphs[i];
                }
            }

            while (_shown.Count > _paragraphs.Count)
            {
                _shown.RemoveAt(_shown.Count - 1);
            }

            if (!ReferenceEquals(TranscriptList.ItemsSource, _shown))
            {
                TranscriptList.ItemsSource = _shown;
            }

            SearchCount.Text = string.Empty;
            UpdateEmptyState(_paragraphs.Count);
            QueueHighlightRefresh();
            return;
        }

        var matches = _paragraphs
            .Where(p => p.Text.Contains(query, StringComparison.OrdinalIgnoreCase)
                || p.Speaker.Contains(query, StringComparison.OrdinalIgnoreCase))
            .ToList();

        TranscriptList.ItemsSource = matches;
        UpdateEmptyState(matches.Count);
        QueueHighlightRefresh();

        // Occurrences, not paragraphs. Every one of them is marked in the text and on the
        // waveform, so counting the paragraphs they happen to sit in reports a different number
        // from the one on screen.
        var hits = matches.Sum(p => Occurrences(p.Text, query));

        SearchCount.Text = hits switch
        {
            0 => "no matches",
            1 => "1 match",
            _ => $"{hits} matches",
        };
    }

    /// <summary>
    /// Follows playback by moving the selection, so the highlight is the same mechanism the user
    /// clicked with rather than a second one that has to be kept in step with it.
    /// </summary>
    private void OnPlaybackPosition(double seconds)
    {
        Interlocked.Exchange(ref _latestPositionBits, BitConverter.DoubleToInt64Bits(seconds));

        // One update in flight at a time, always carrying the newest position. Twenty arrive a
        // second whatever the UI is doing, and queueing each one means a repaint that costs more
        // than its fifty milliseconds puts the queue permanently behind: the marker then replays
        // the past, a few words back where the paragraphs are short and sentences back where
        // they are long, and it cannot catch up while sound keeps coming. A dropped stale
        // position is invisible; an accumulated one was not.
        if (Interlocked.Exchange(ref _positionUpdateQueued, 1) == 1)
        {
            return;
        }

        _dispatcher.TryEnqueue(() =>
        {
            // Cleared before reading, so a position arriving after the read queues a fresh pass.
            Interlocked.Exchange(ref _positionUpdateQueued, 0);
            var latest = BitConverter.Int64BitsToDouble(Interlocked.Read(ref _latestPositionBits));

            // Ignored while dragging: the pointer is the authority then, and letting playback
            // fight it makes the waveform jitter under the finger.
            if (_scrubbing)
            {
                return;
            }

            _position = latest;
            MovePlayhead(latest);
            HighlightAt(latest, bringIntoView: false);
            FollowSpokenWord();

            if (_followPlayback)
            {
                KeepPlayingWordInView();
            }
        });
    }

    /// <summary>The newest reported playback position, as the bits of a double.</summary>
    private long _latestPositionBits;

    /// <summary>Whether a position update is already waiting for the UI thread.</summary>
    private int _positionUpdateQueued;

    private void OnPlaybackStopped() =>
        _dispatcher.TryEnqueue(() =>
        {
            UpdatePlayIcon();

            // Nothing is being said any more, so nothing should look as though it is.
            _lit = null;
            _markedWord = -1;

            foreach (var visible in _realised.ToList())
            {
                if (TranscriptList.ContainerFromItem(visible) is ContentControl container
                    && container.ContentTemplateRoot is FrameworkElement root
                    && FindBodyText(root) is { } body)
                {
                    HighlightMatches(body, visible);
                }
            }
        });


    /// <summary>
    /// Copies what is selected, or the whole transcript when nothing is. Each paragraph is its
    /// own block and a drag selects within one, so the button is also the way to take the lot —
    /// and it works mid-run, copying whatever has been transcribed so far.
    /// </summary>
    private void OnCopy(object sender, RoutedEventArgs e)
    {
        var selected = _selecting?.SelectedText;
        var package = new Windows.ApplicationModel.DataTransfer.DataPackage();

        package.SetText(string.IsNullOrEmpty(selected)
            ? _viewModel.Export(TranscriptFormat.PlainText)
            : selected);

        Windows.ApplicationModel.DataTransfer.Clipboard.SetContent(package);

        StatusText.Text = string.IsNullOrEmpty(selected)
            ? _viewModel.IsBusy ? "Copied the transcript so far." : "Transcript copied."
            : "Selection copied.";
    }

    private async void OnSave(object sender, RoutedEventArgs e) => await SaveViaPickerAsync();

    /// <summary>
    /// Offers the save dialog and reports whether anything was actually written — which is what
    /// closing needs to know, since a cancelled picker means the user changed their mind.
    /// </summary>
    private async Task<bool> SaveViaPickerAsync()
    {
        var picker = new FileSavePicker { SuggestedFileName = _viewModel.SourceName };
        InitializeWithWindow.Initialize(picker, WindowNative.GetWindowHandle(this));

        // First in the list, so it is what the dialog offers by default. The others keep the
        // words; only this one keeps the recording with them.
        picker.FileTypeChoices.Add("Transcript and audio", [TranscriptArchive.Extension]);
        picker.FileTypeChoices.Add("Text", [".txt"]);
        picker.FileTypeChoices.Add("Markdown", [".md"]);
        picker.FileTypeChoices.Add("Subtitles", [".srt"]);

        var file = await picker.PickSaveFileAsync();
        if (file is null)
        {
            return false;
        }

        var extension = Path.GetExtension(file.Name).ToLowerInvariant();

        if (TranscriptArchive.IsArchive(file.Name))
        {
            try
            {
                await Task.Run(() => _viewModel.SaveArchive(file.Path));
                StatusText.Text = $"Saved to {file.Path}, with the recording.";
                return true;
            }
            catch (Exception exception)
            {
                StatusText.Text = $"Could not save: {exception.Message}";
                return false;
            }
        }

        var format = extension switch
        {
            ".md" => TranscriptFormat.Markdown,
            ".srt" => TranscriptFormat.SubRip,
            _ => TranscriptFormat.PlainText,
        };

        await Windows.Storage.FileIO.WriteTextAsync(file, _viewModel.Export(format));

        StatusText.Text = $"Saved to {file.Path}";
        return true;
    }

    /// <summary>
    /// Stops the window closing over unsaved work without asking.
    /// <para>
    /// The recording behind a transcript often exists nowhere but this window's memory — a live
    /// recording never had a file, and a transcription is minutes of model time — so an
    /// accidental close is the one click in the app that destroys something irreplaceable.
    /// A transcript opened from a file and left alone closes silently; it is already safe.
    /// </para>
    /// </summary>
    private void OnWindowClosing(AppWindow sender, AppWindowClosingEventArgs e)
    {
        if (_closeConfirmed || !_viewModel.HasUnsavedWork)
        {
            return;
        }

        // The event cannot wait on a dialog, so the close is refused and asked about; closing
        // again is done here once the answer is known.
        e.Cancel = true;

        if (!_confirmingClose)
        {
            _confirmingClose = true;
            _ = ConfirmCloseAsync();
        }
    }

    private async Task ConfirmCloseAsync()
    {
        try
        {
            var dialog = new ContentDialog
            {
                XamlRoot = Content.XamlRoot,
                Title = "Save this transcript?",
                Content = "It exists only in this window until it is saved. Saving keeps the "
                    + "words and the recording together in one file; discarding lets both go.",
                PrimaryButtonText = "Save",
                SecondaryButtonText = "Discard",
                CloseButtonText = "Cancel",
                DefaultButton = ContentDialogButton.Primary,
            };

            var choice = await dialog.ShowAsync();

            if (choice == ContentDialogResult.None)
            {
                return;
            }

            if (choice == ContentDialogResult.Primary && !await SaveViaPickerAsync())
            {
                // A cancelled picker or a failed save is not consent to lose the work.
                return;
            }

            _closeConfirmed = true;
            Close();
        }
        finally
        {
            _confirmingClose = false;
        }
    }

    /// <summary>Whether losing the transcript on close has been explicitly agreed to.</summary>
    private bool _closeConfirmed;

    private bool _confirmingClose;

    private async void OnDiscard(object sender, RoutedEventArgs e)
    {
        // Confirmed, because there is nowhere to get it back from: the audio lives only in
        // memory and goes with it.
        var dialog = new ContentDialog
        {
            XamlRoot = Content.XamlRoot,
            Title = "Discard this transcript?",
            Content = "The transcript and the recording behind it will be gone. "
                + "Nothing has been written to disk unless you saved it.",
            PrimaryButtonText = "Discard",
            CloseButtonText = "Keep",
            DefaultButton = ContentDialogButton.Close,
        };

        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
        {
            _viewModel.Discard();
        }
    }

    /// <summary>
    /// One Open for both kinds of file, as on the Mac: which one it is decides what happens,
    /// and the picker shows both, so nobody has to know in advance which button to reach for.
    /// </summary>
    private async void OnOpen(object sender, RoutedEventArgs e)
    {
        // The button's own state, so the keyboard shortcut obeys the same rules as the click.
        if (!OpenFileButton.IsEnabled)
        {
            return;
        }

        var paths = OpenFilesDialog.Show(
            WindowNative.GetWindowHandle(this),
            "Open a recording or transcript, or several parts of one recording",
            "Recordings and transcripts",
            AudioFileLoader.SupportedExtensions.Concat(TranscriptArchive.Extensions));

        if (paths.Count > 0)
        {
            await OpenPathsAsync(paths);
        }
    }

    private void OnOpenAccelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    {
        OnOpen(sender, new RoutedEventArgs());
        args.Handled = true;
    }

    private async void OnSaveAccelerator(KeyboardAccelerator sender, KeyboardAcceleratorInvokedEventArgs args)
    {
        args.Handled = true;

        if (SaveButton.IsEnabled)
        {
            await SaveViaPickerAsync();
        }
    }


    private async void OnToggleRecording(object sender, RoutedEventArgs e)
    {
        if (_viewModel.IsRecording)
        {
            await _viewModel.StopRecordingAsync();
        }
        else
        {
            await _viewModel.StartRecordingAsync();
        }
    }

    private void OnCancel(object sender, RoutedEventArgs e) => _viewModel.Cancel();

    private async void OnEditTerms(object sender, RoutedEventArgs e) =>
        await TermsDialog.ShowAsync(Content.XamlRoot, _viewModel);

    /// <summary>Shows the saved pace each time, so the slider never disagrees with the setting.</summary>
    private void OnPaceFlyoutOpening(object? sender, object e)
    {
        PaceSlider.Value = (int)_viewModel.Pace;
        PaceDescriptionText.Text = _viewModel.PaceDescription;
        _paceShown = true;
    }

    /// <summary>
    /// False until the slider has been shown the saved pace. A slider reports its first value
    /// while the window is being built, and taking that as a choice would quietly reset the
    /// user's setting to the slider's starting position on every launch.
    /// </summary>
    private bool _paceShown;

    private void OnPaceChanged(object sender, RangeBaseValueChangedEventArgs e)
    {
        if (!_paceShown)
        {
            return;
        }

        _viewModel.Pace = (WorkPace)(int)Math.Round(e.NewValue);
        PaceDescriptionText.Text = _viewModel.PaceDescription;
    }

    /// <summary>
    /// Asks how many people are talking, then works the speakers out again.
    /// <para>
    /// The count is the one thing the listener knows and the algorithm cannot. Inferring it from
    /// a distance threshold fails in both directions at once on a real recording — two people
    /// who sound alike merge while one who leaned towards the microphone splits in two — and no
    /// single threshold fixes both. Being told there are three ends the argument.
    /// </para>
    /// </summary>
    private async void OnEditSpeakers(object sender, RoutedEventArgs e)
    {
        var choices = new ComboBox { SelectedIndex = 0, MinWidth = 220 };
        choices.Items.Add("Work it out automatically");

        for (var n = 1; n <= _viewModel.MostSpeakers; n++)
        {
            choices.Items.Add(n == 1 ? "1 speaker" : $"{n} speakers");
        }

        var dialog = new ContentDialog
        {
            XamlRoot = Content.XamlRoot,
            Title = "How many speakers?",
            Content = new StackPanel
            {
                Spacing = 12,
                Children =
                {
                    choices,
                    new TextBlock
                    {
                        Text = "Telling LocalScribe the number is far more reliable than letting it "
                            + "guess. Guessing tends to go wrong in both directions on the same "
                            + "recording, merging two voices that sound alike while splitting one "
                            + "that changes distance from the microphone.",
                        TextWrapping = TextWrapping.Wrap,
                        Opacity = 0.8,
                    },
                },
            },
            PrimaryButtonText = "Find speakers",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };

        if (await dialog.ShowAsync() != ContentDialogResult.Primary)
        {
            return;
        }

        var speakers = choices.SelectedIndex == 0 ? (int?)null : choices.SelectedIndex;

        await _viewModel.FindSpeakersAsync(speakers);
    }
}

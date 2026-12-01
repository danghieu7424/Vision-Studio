use crate::{PipelineProgress, run_cli_mode};
use anyhow::{Context, Result};
use crossterm::{
    cursor::Show,
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Paragraph},
};
use std::{
    collections::VecDeque,
    io::{self, Write},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};
use tokio::task::JoinHandle;
use tui::{FormWidget, Icons, StatusBarWidget, TabsWidget, TaskWidget, Theme};

const MAX_LOG_LINES: usize = 10_000;

type LogStore = Arc<Mutex<VecDeque<String>>>;

struct LogWriter {
    logs: LogStore,
    pending: Vec<u8>,
}

impl LogWriter {
    fn new(logs: LogStore) -> Self {
        Self {
            logs,
            pending: Vec::new(),
        }
    }

    fn publish_pending(&mut self) -> io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let line = String::from_utf8_lossy(&self.pending)
            .trim_end_matches(['\r', '\n'])
            .to_string();
        self.pending.clear();
        let mut logs = self
            .logs
            .lock()
            .map_err(|_| io::Error::other("TUI log buffer lock was poisoned"))?;
        logs.push_back(line);
        while logs.len() > MAX_LOG_LINES {
            logs.pop_front();
        }
        Ok(())
    }
}

impl Write for LogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(buf);
        while let Some(newline) = self.pending.iter().position(|byte| *byte == b'\n') {
            let remaining = self.pending.split_off(newline + 1);
            self.publish_pending()?;
            self.pending = remaining;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.publish_pending()
    }
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(error) = execute!(stdout, EnterAlternateScreen, EnableMouseCapture) {
            let _ = disable_raw_mode();
            return Err(error);
        }
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        let _ = execute!(stdout, DisableMouseCapture, LeaveAlternateScreen, Show);
        let _ = disable_raw_mode();
    }
}

pub(crate) async fn run_tui_mode(args: Vec<String>) -> Result<()> {
    let logs = Arc::new(Mutex::new(VecDeque::new()));
    let log_writer = Arc::clone(&logs);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_ansi(false)
        .with_writer(move || LogWriter::new(Arc::clone(&log_writer)))
        .try_init()
        .map_err(|error| anyhow::anyhow!("Could not initialize TUI log capture: {error}"))?;

    let _terminal_guard = TerminalGuard::enter().context("Could not enter terminal UI mode")?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).context("Could not initialize TUI terminal")?;

    let (progress_tx, progress_rx) = mpsc::channel::<PipelineProgress>();
    let worker: JoinHandle<Result<()>> =
        tokio::spawn(async move { run_cli_mode(&args, Some(progress_tx)).await });
    let mut worker = Some(worker);
    let mut result = None;
    let mut logs_tabs = TabsWidget::new("pipeline_logs", vec!["Logs"]);
    logs_tabs.focus();
    let mut task = TaskWidget::new_loading(
        "pipeline_progress",
        "VisionSub Pipeline",
        "Đang khởi chạy pipeline...",
        Theme::CYAN,
    );
    let started = Instant::now();
    let mut last_tick = Instant::now();
    let mut exit_requested = false;

    loop {
        while let Ok(update) = progress_rx.try_recv() {
            apply_pipeline_progress(&mut task, update, started);
        }

        if worker.as_ref().is_some_and(JoinHandle::is_finished) {
            let finished = worker
                .take()
                .ok_or_else(|| anyhow::anyhow!("Pipeline task disappeared before completion"))?
                .await
                .context("Pipeline task failed to join")?;
            while progress_rx.try_recv().is_ok() {}
            match &finished {
                Ok(()) => {
                    task.switch_to_progress(
                        "Hoàn tất",
                        1,
                        "tác vụ",
                        elapsed_text(started),
                        "Pipeline đã hoàn tất; nhấn q hoặc Esc để thoát",
                    );
                    task.color = Theme::SUCCESS;
                    task.update_progress(1, elapsed_text(started));
                }
                Err(error) => {
                    task.switch_to_progress(
                        "Thất bại",
                        1,
                        "tác vụ",
                        elapsed_text(started),
                        sanitize_terminal_text(&error.to_string()),
                    );
                    task.color = Theme::ERROR;
                    task.update_progress(1, elapsed_text(started));
                }
            }
            result = Some(finished);
        }

        let log_lines = logs
            .lock()
            .map_err(|_| anyhow::anyhow!("TUI log buffer lock was poisoned"))?
            .iter()
            .cloned()
            .map(log_line)
            .collect::<Vec<_>>();

        terminal.draw(|frame| {
            let layout = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Length(4),
                    Constraint::Min(4),
                    Constraint::Length(1),
                ])
                .split(frame.area());

            let header = Paragraph::new(Line::from(vec![
                Span::styled(Icons::BUILD, Style::default().fg(Theme::CYAN)),
                Span::styled(
                    " VISION-SUB STUDIO",
                    Style::default().fg(Theme::FG).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "  OCR · SHERPA · DUBBING",
                    Style::default().fg(Theme::MUTED),
                ),
            ]))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Theme::NEUTRAL_100)),
            )
            .style(Style::default().bg(Theme::BG));
            frame.render_widget(header, layout[0]);

            let progress_area = Block::default()
                .title(" Pipeline ")
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(Theme::NEUTRAL_100));
            let task_area = progress_area.inner(layout[1]);
            frame.render_widget(progress_area, layout[1]);
            task.render(task_area, frame);

            logs_tabs.render_container(layout[2], log_lines, frame);

            let status = StatusBarWidget::new()
                .with_left(Span::styled(
                    if logs_tabs.is_auto_scroll() {
                        format!("{} Theo log", Icons::SUCCESS)
                    } else {
                        format!("{} Đang xem log cũ", Icons::INFO)
                    },
                    Style::default().fg(if logs_tabs.is_auto_scroll() {
                        Theme::SUCCESS
                    } else {
                        Theme::SECONDARY
                    }),
                ))
                .with_right(Span::styled(
                    if result.is_some() {
                        "↑/↓ cuộn · End theo đáy · q/Esc/Ctrl+C thoát".to_string()
                    } else if exit_requested {
                        "Đang chạy · sẽ thoát sau khi hoàn tất".to_string()
                    } else {
                        "↑/↓ cuộn · End theo đáy · q/Esc/Ctrl+C chờ hoàn tất".to_string()
                    },
                    Style::default().fg(Theme::SECONDARY),
                ));
            status.render(layout[3], frame);
        })?;

        if last_tick.elapsed() >= Duration::from_millis(80) {
            task.tick();
            last_tick = Instant::now();
        }

        if result.is_some() && exit_requested {
            break;
        }
        if event::poll(Duration::from_millis(50))? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    let exit_key = matches!(key.code, KeyCode::Esc | KeyCode::Char('q'))
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(event::KeyModifiers::CONTROL));
                    if exit_key {
                        if result.is_some() {
                            break;
                        }
                        exit_requested = true;
                    } else {
                        logs_tabs.handle_event(key);
                    }
                }
                Event::Mouse(mouse) => {
                    logs_tabs.handle_mouse_event(mouse);
                }
                _ => {}
            }
        }
    }

    drop(terminal);
    match result.ok_or_else(|| anyhow::anyhow!("Pipeline closed before reporting completion"))? {
        Ok(()) => Ok(()),
        Err(error) => Err(error),
    }
}

fn apply_pipeline_progress(task: &mut TaskWidget, update: PipelineProgress, started: Instant) {
    let stage = sanitize_terminal_text(&update.stage);
    let detail = sanitize_terminal_text(&update.detail);
    match update.total {
        Some(total) => {
            let elapsed = elapsed_text(started);
            task.switch_to_progress(stage, total, update.unit, elapsed.clone(), detail);
            task.update_progress(update.current, elapsed);
        }
        None => {
            *task = TaskWidget::new_loading("pipeline_progress", stage, detail, Theme::CYAN);
        }
    }
}

fn elapsed_text(started: Instant) -> String {
    format!("{}s", started.elapsed().as_secs())
}

fn log_line(message: String) -> Line<'static> {
    let message = sanitize_terminal_text(&message);
    let (icon, color) = if message.contains("ERROR") || message.contains("error") {
        (Icons::ERROR, Theme::ERROR)
    } else if message.contains("WARN") || message.contains("warning") {
        (Icons::WARNING, Theme::WARNING)
    } else if message.contains("DONE") || message.contains("Hoàn tất") {
        (Icons::SUCCESS, Theme::SUCCESS)
    } else {
        (Icons::INFO, Theme::SECONDARY)
    };

    if let Some((timestamp, remainder)) = message.split_once(' ')
        && let Some((level, body)) = remainder.split_once(' ')
    {
        let level_color = match level {
            "ERROR" => Theme::ERROR,
            "WARN" => Theme::WARNING,
            "INFO" => Theme::CYAN,
            "DEBUG" | "TRACE" => Theme::MUTED,
            _ => {
                return Line::from(vec![
                    Span::styled(icon, Style::default().fg(color)),
                    Span::styled(message, Style::default().fg(Theme::FG)),
                ]);
            }
        };
        return Line::from(vec![
            Span::styled(icon, Style::default().fg(color)),
            Span::styled(format!(" {timestamp} "), Style::default().fg(Theme::MUTED)),
            Span::styled(
                format!("[{level}] "),
                Style::default()
                    .fg(level_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(body.to_string(), Style::default().fg(Theme::FG)),
        ]);
    }

    Line::from(vec![
        Span::styled(icon, Style::default().fg(color)),
        Span::styled(message, Style::default().fg(Theme::FG)),
    ])
}

fn sanitize_terminal_text(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::{PipelineProgress, apply_pipeline_progress, log_line, sanitize_terminal_text};
    use std::time::Instant;
    use tui::{TaskState, Theme};

    #[test]
    fn terminal_text_does_not_forward_control_characters() {
        assert_eq!(sanitize_terminal_text("status\u{1b}[31m\n"), "status[31m");
    }

    #[test]
    fn pipeline_progress_uses_loading_only_without_a_known_total() {
        let started = Instant::now();
        let mut task = super::TaskWidget::new_loading(
            "pipeline_progress",
            "Preparing",
            "Starting",
            super::Theme::CYAN,
        );

        apply_pipeline_progress(
            &mut task,
            PipelineProgress {
                stage: "MDX-Net".to_string(),
                current: 0,
                total: Some(38),
                unit: "chunk".to_string(),
                detail: "Chunk 0/38".to_string(),
            },
            started,
        );
        assert!(matches!(
            &task.state,
            TaskState::Running {
                current: 0,
                total: 38,
                ..
            }
        ));

        apply_pipeline_progress(
            &mut task,
            PipelineProgress {
                stage: "Preparing".to_string(),
                current: 0,
                total: None,
                unit: "step".to_string(),
                detail: "Waiting for media".to_string(),
            },
            started,
        );
        assert!(matches!(&task.state, TaskState::Loading { .. }));
    }

    #[test]
    fn log_lines_style_timestamp_and_severity_separately() {
        let line = log_line("2026-12-01T15:00:00Z INFO core: ready".to_string());

        assert_eq!(line.spans[1].content, " 2026-12-01T15:00:00Z ");
        assert_eq!(line.spans[2].content, "[INFO] ");
        assert_eq!(line.spans[2].style.fg, Some(Theme::CYAN));
    }
}

//! Interactive chat TUI. Generation runs on the main thread; its streaming
//! callback redraws the transcript and polls for cancellation.

use crate::RunArgs;
use crossterm::cursor::Show;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hoshino_chat::ChatMessage;
use hoshino_core::GenerateOptions;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Position};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph};
use ratatui::{Frame, Terminal};
use std::io::{Stdout, stdout};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
}

struct Entry {
    role: Role,
    reasoning: String,
    content: String,
}

struct App {
    transcript: Vec<Entry>,
    input: String,
    thinking: bool,
    effort: String,
    budget: Option<usize>,
    scroll: u16,
    follow: bool,
}

type Term = Terminal<CrosstermBackend<Stdout>>;

pub fn run(args: &RunArgs, reasoning_effort: &str, reasoning_budget: Option<usize>) {
    let thinking = match reasoning_effort.to_ascii_lowercase().as_str() {
        "none" | "off" | "false" => false,
        "minimal" | "low" | "medium" | "high" => true,
        other => {
            eprintln!("unknown reasoning_effort `{other}`");
            std::process::exit(1);
        }
    };
    let effort = reasoning_effort.to_ascii_lowercase();
    let (tok, mut model, template) = match crate::load_runner(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let think_end = if thinking {
        match reasoning_budget {
            Some(budget) => {
                let ids = match tok.encode("</think>") {
                    Ok(ids) => ids,
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                };
                let [end] = ids.as_slice() else {
                    eprintln!("reasoning_budget needs </think> to be one token in this vocabulary");
                    std::process::exit(1);
                };
                Some((budget, *end))
            }
            None => None,
        }
    } else {
        None
    };

    let mut terminal = match setup_terminal() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let mut app = App {
        transcript: Vec::new(),
        input: String::new(),
        thinking,
        effort,
        budget: reasoning_budget,
        scroll: 0,
        follow: true,
    };
    let mut messages: Vec<ChatMessage> = Vec::new();
    let mut stops: Vec<String> = vec![
        tok.eos_token(),
        "<|im_end|>".into(),
        "<|eot_id|>".into(),
        "</s>".into(),
    ];
    stops.retain(|s| !s.is_empty());
    stops.sort();
    stops.dedup();

    let result = event_loop(
        &mut terminal,
        &mut app,
        &mut messages,
        &tok,
        &mut model,
        &template,
        &stops,
        args.max_tokens,
        think_end,
    );
    let _ = restore_terminal(&mut terminal);
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_arguments)]
fn event_loop(
    terminal: &mut Term,
    app: &mut App,
    messages: &mut Vec<ChatMessage>,
    tok: &hoshino_text::PromptTokenizer,
    model: &mut Box<dyn hoshino_core::ModelArch>,
    template: &hoshino_chat::ChatTemplate,
    stops: &[String],
    max_tokens: usize,
    think_end: Option<(usize, u32)>,
) -> Result<(), String> {
    loop {
        terminal.draw(|f| draw(f, app)).map_err(|e| e.to_string())?;
        let event = event::read().map_err(|e| e.to_string())?;
        let Event::Key(key) = event else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') => return Ok(()),
                KeyCode::Char('d') if app.input.is_empty() => return Ok(()),
                _ => {}
            }
            continue;
        }
        match key.code {
            KeyCode::Enter => {
                let line = app.input.trim().to_string();
                if line.is_empty() {
                    continue;
                }
                app.input.clear();
                if line == "/exit" || line == "/quit" {
                    return Ok(());
                }
                if line == "/reset" {
                    app.transcript.clear();
                    messages.clear();
                    continue;
                }
                submit(
                    terminal, app, messages, tok, model, template, stops, &line, max_tokens,
                    think_end,
                );
            }
            KeyCode::Backspace => {
                app.input.pop();
            }
            KeyCode::Char(c) => app.input.push(c),
            KeyCode::PageUp => {
                app.follow = false;
                app.scroll = app.scroll.saturating_sub(5);
            }
            KeyCode::PageDown => {
                app.scroll = app.scroll.saturating_add(5);
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit(
    terminal: &mut Term,
    app: &mut App,
    messages: &mut Vec<ChatMessage>,
    tok: &hoshino_text::PromptTokenizer,
    model: &mut Box<dyn hoshino_core::ModelArch>,
    template: &hoshino_chat::ChatTemplate,
    stops: &[String],
    line: &str,
    max_tokens: usize,
    think_end: Option<(usize, u32)>,
) {
    messages.push(ChatMessage::new("user", line.to_string()));
    app.transcript.push(Entry {
        role: Role::User,
        reasoning: String::new(),
        content: line.to_string(),
    });
    let prompt = match template.render_with(
        messages,
        true,
        app.thinking,
        Some(&app.effort),
        &tok.bos_token(),
        &tok.eos_token(),
    ) {
        Ok(p) => p,
        Err(e) => {
            messages.pop();
            app.transcript.pop();
            app.transcript.push(Entry {
                role: Role::Assistant,
                reasoning: String::new(),
                content: format!("error: {e}"),
            });
            return;
        }
    };
    let ids = match tok.encode(&prompt) {
        Ok(ids) => ids,
        Err(e) => {
            messages.pop();
            app.transcript.pop();
            app.transcript.push(Entry {
                role: Role::Assistant,
                reasoning: String::new(),
                content: format!("error: {e}"),
            });
            return;
        }
    };

    app.transcript.push(Entry {
        role: Role::Assistant,
        reasoning: String::new(),
        content: String::new(),
    });
    let idx = app.transcript.len() - 1;
    app.follow = true;
    let mut parser = hoshino_chat::parser::for_model(
        &model.name(),
        stops.to_vec(),
        app.thinking,
        hoshino_chat::parser::prompt_opens_thinking(&prompt),
    );
    let mut gen_ids: Vec<u32> = Vec::new();
    let mut opts = GenerateOptions::greedy(max_tokens);
    if let Some((budget, end)) = think_end {
        opts.reasoning_budget = Some(budget);
        opts.think_end = Some(end);
    }

    let result = model.generate_stream(&ids, &opts, true, &mut |tok_id| {
        gen_ids.push(tok_id);
        let raw = tok.decode(&gen_ids);
        let piece = hoshino_chat::decoded_suffix(parser.raw(), &raw, false);
        if !piece.is_empty() {
            parser.push(piece, &mut |_| {});
            let out = parser.output();
            app.transcript[idx].reasoning.clone_from(&out.reasoning);
            app.transcript[idx].content.clone_from(&out.content);
            let _ = terminal.draw(|f| draw(f, app));
        }
        if event::poll(Duration::ZERO).unwrap_or(false) {
            if let Ok(Event::Key(k)) = event::read()
                && k.kind == KeyEventKind::Press
                && k.code == KeyCode::Char('c')
                && k.modifiers.contains(KeyModifiers::CONTROL)
            {
                return false;
            }
        }
        !stops.iter().any(|s| parser.raw().contains(s.as_str()))
    });
    let raw = tok.decode(&gen_ids);
    let tail = hoshino_chat::decoded_suffix(parser.raw(), &raw, true);
    if !tail.is_empty() {
        parser.push(tail, &mut |_| {});
    }
    parser.finish(&mut |_| {});
    let out = parser.output();
    app.transcript[idx].reasoning.clone_from(&out.reasoning);
    app.transcript[idx].content.clone_from(&out.content);
    match result {
        Ok(_) => {
            messages.push(ChatMessage::new(
                "assistant",
                out.content.trim().to_string(),
            ));
        }
        Err(e) => {
            messages.pop();
            app.transcript[idx].content = format!("error: {e}");
        }
    }
}

fn draw(frame: &mut Frame, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(3),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(frame.area());

    let width = chunks[0].width.saturating_sub(2).max(1) as usize;
    let mut raw: Vec<(String, Style)> = Vec::new();
    let user_style = Style::default()
        .fg(Color::Cyan)
        .add_modifier(Modifier::BOLD);
    let assistant_style = Style::default()
        .fg(Color::Magenta)
        .add_modifier(Modifier::BOLD);
    let reasoning_style = Style::default()
        .fg(Color::DarkGray)
        .add_modifier(Modifier::ITALIC);
    for entry in &app.transcript {
        match entry.role {
            Role::User => {
                raw.push(("you".to_string(), user_style));
                for l in entry.content.lines() {
                    raw.push((format!("  {l}"), Style::default()));
                }
            }
            Role::Assistant => {
                raw.push(("hoshino".to_string(), assistant_style));
                for l in entry.reasoning.lines() {
                    raw.push((format!("  {l}"), reasoning_style));
                }
                for l in entry.content.lines() {
                    raw.push((format!("  {l}"), Style::default()));
                }
            }
        }
        raw.push((String::new(), Style::default()));
    }
    let mut lines: Vec<Line> = Vec::new();
    for (text, style) in raw {
        let wrapped = wrap_text(&text, width);
        for piece in wrapped {
            lines.push(Line::from(Span::styled(piece, style)));
        }
    }

    let total = lines.len() as u16;
    let transcript =
        Paragraph::new(lines).block(Block::default().borders(Borders::ALL).title(" transcript "));
    let height = chunks[0].height.saturating_sub(2);
    let max_scroll = total.saturating_sub(height);
    let scroll = if app.follow {
        max_scroll
    } else {
        app.scroll.min(max_scroll)
    };
    frame.render_widget(transcript.scroll((scroll, 0)), chunks[0]);

    let input_title = match (app.thinking, app.budget) {
        (true, Some(b)) => format!(" input · thinking {}/{} ", app.effort, b),
        (true, None) => format!(" input · thinking {} ", app.effort),
        (false, _) => " input · thinking off ".to_string(),
    };
    frame.render_widget(
        Paragraph::new(app.input.as_str()).block(
            Block::default()
                .borders(Borders::ALL)
                .title(input_title)
                .title(" Enter send "),
        ),
        chunks[1],
    );
    let inner_w = chunks[1].width.saturating_sub(2) as usize;
    let cursor_x = chunks[1].x + 1 + (app.input.chars().count().min(inner_w) as u16);
    let cursor_y = chunks[1].y + 1;
    frame.set_cursor_position(Position::new(cursor_x, cursor_y));
    frame.render_widget(
        Paragraph::new(" Ctrl-C quit · /reset · /exit").style(Style::default().fg(Color::DarkGray)),
        chunks[2],
    );
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.split('\n') {
        if line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut count = 0usize;
        for ch in line.chars() {
            if count == width {
                out.push(std::mem::take(&mut current));
                count = 0;
            }
            current.push(ch);
            count += 1;
        }
        out.push(current);
    }
    out
}

fn setup_terminal() -> std::io::Result<Term> {
    enable_raw_mode()?;
    let mut out = stdout();
    execute!(out, EnterAlternateScreen)?;
    Terminal::new(CrosstermBackend::new(out))
}

fn restore_terminal(terminal: &mut Term) -> std::io::Result<()> {
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen, Show)?;
    terminal.show_cursor()
}

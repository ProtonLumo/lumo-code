//! Whole-screen snapshots: drive the App with engine events and keys, render through the real
//! inline renderer into a vt100 emulator, and compare scrollback + screen as text.

use crossterm::event::{Event as TermEvent, KeyCode, KeyEvent, KeyModifiers};
use lumo_core::{Control, Event, Mode, SessionInfo, ToolCallView};
use lumo_tools::{Detail, Effect, ToolOutput};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::app::App;
use crate::complete::FileIndex;
use crate::screen::Screen;
use crate::theme::SPINNER;

pub(crate) struct Term {
    pub(crate) app: App,
    screen: Screen<Vec<u8>>,
    vt: vt100::Parser,
    pub(crate) controls: UnboundedReceiver<Control>,
    cols: u16,
    rows: u16,
}

impl Term {
    pub(crate) fn new(cols: u16, rows: u16) -> Self {
        Self::build(cols, rows, false)
    }

    /// Like a real start-up: the app knows the terminal size, so the splash logo can show.
    pub(crate) fn sized(cols: u16, rows: u16) -> Self {
        Self::build(cols, rows, true)
    }

    fn build(cols: u16, rows: u16, sized: bool) -> Self {
        Self::start(cols, rows, sized, info())
    }

    /// A fresh start-up whose first session event carries `info`.
    fn start(cols: u16, rows: u16, sized: bool, info: SessionInfo) -> Self {
        crossterm::style::Colored::set_ansi_color_disabled(false);
        let (tx, rx) = unbounded_channel();
        let mut app = App::new(tx, None);
        app.set_context(Default::default());
        if sized {
            app.set_size(cols as usize, rows as usize);
        }
        let mut t = Self {
            app,
            screen: Screen::new(Vec::new()),
            vt: vt100::Parser::new(rows, cols, 1000),
            controls: rx,
            cols,
            rows,
        };
        t.event(Event::Session { info });
        t.event(Event::Idle);
        t
    }

    pub(crate) fn frame(&mut self) {
        let (commit, live, cursor) = self.app.view(self.cols as usize, self.rows as usize);
        self.screen.draw(&commit, live, cursor).unwrap();
        let bytes = std::mem::take(self.screen.out_mut());
        self.vt.process(&bytes);
    }

    pub(crate) fn event(&mut self, e: Event) -> &mut Self {
        self.app.on_event(e);
        self.frame();
        self
    }

    pub(crate) fn key(&mut self, code: KeyCode, mods: KeyModifiers) -> &mut Self {
        self.app.on_input(TermEvent::Key(KeyEvent::new(code, mods)));
        self.frame();
        self
    }

    pub(crate) fn typ(&mut self, s: &str) -> &mut Self {
        for c in s.chars() {
            self.key(KeyCode::Char(c), KeyModifiers::NONE);
        }
        self
    }

    /// Scrollback and screen as text, with the cursor marked and volatile bits normalised.
    pub(crate) fn text(&mut self) -> String {
        let cols = self.cols;
        let s = self.vt.screen_mut();
        s.set_scrollback(usize::MAX);
        let history = s.scrollback();
        let mut lines = Vec::new();
        for off in (1..=history).rev() {
            s.set_scrollback(off);
            lines.push(s.rows(0, cols).next().unwrap_or_default());
        }
        s.set_scrollback(0);
        let (cr, cc) = s.cursor_position();
        let hide = s.hide_cursor();
        for (i, mut row) in s.rows(0, cols).enumerate() {
            if !hide && i == cr as usize {
                let at = row
                    .char_indices()
                    .nth(cc as usize)
                    .map_or(row.len(), |(b, _)| b);
                if at >= row.len() {
                    row.push_str(&" ".repeat(cc as usize - row.chars().count()));
                }
                row.insert(at.min(row.len()), '█');
            }
            lines.push(row);
        }
        while lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.pop();
        }
        let mut out = lines
            .iter()
            .map(|l| l.trim_end())
            .collect::<Vec<_>>()
            .join("\n")
            .replace(env!("CARGO_PKG_VERSION"), "X.Y.Z");
        for s in &SPINNER[1..] {
            out = out.replace(s, SPINNER[0]);
        }
        out
    }

    /// Foreground colours of the cells that make up `needle` on the first row containing it.
    fn colours_of(&mut self, needle: &str) -> Vec<vt100::Color> {
        let cols = self.cols;
        let s = self.vt.screen();
        for (r, row) in s.rows(0, cols).enumerate() {
            if let Some(c) = row.find(needle) {
                let start = row[..c].chars().count() as u16;
                return (start..start + needle.chars().count() as u16)
                    .filter_map(|c| s.cell(r as u16, c).map(|cell| cell.fgcolor()))
                    .collect();
            }
        }
        panic!("{needle:?} not on screen");
    }

    /// The menu's rows: everything below the rule that closes the prompt, read off the screen
    /// rather than through `text()`, which trims the blank rows the menu pads with.
    pub(crate) fn menu_rows(&mut self) -> Vec<String> {
        let cols = self.cols;
        let rows = self.vt.screen().size().0;
        let rule = (0..rows)
            .rev()
            .find(|r| {
                self.vt
                    .screen()
                    .cell(*r, 0)
                    .is_some_and(|c| c.contents() == "─")
            })
            .unwrap_or(0);
        (rule + 1..rows)
            .map(|r| {
                self.vt
                    .screen()
                    .rows(0, cols)
                    .nth(r as usize)
                    .unwrap_or_default()
            })
            .collect()
    }
}

fn info() -> SessionInfo {
    SessionInfo {
        id: "0f1e2d3c-0000-4000-8000-000000000000".into(),
        path: "/tmp/lumo/session.jsonl".into(),
        root: "/work/demo".into(),
        provider: "lumo".into(),
        model: "lumo-lite".into(),
        mode: Mode::Ask,
        encrypted: true,
        privacy_guard: false,
        privacy_ml: false,
        harness: "lumo".into(),
        resumed: false,
        device_key: "a1b2c3d4e5f60718".into(),
        terse: true,
        mcp: vec![],
        name: None,
    }
}

#[test]
fn splash_shows_the_account_and_plan() {
    let (tx, _rx) = unbounded_channel();
    let mut app = App::new(tx, None);
    app.set_context(Default::default());
    app.set_account(Some(crate::Account {
        who: "ada@proton.me".into(),
        plan: Some("Lumo Plus".into()),
    }));
    app.on_event(Event::Session { info: info() });
    let (commit, ..) = app.view(100, 30);
    let rows: Vec<String> = commit.iter().map(|l| crate::text::plain(l)).collect();
    assert!(
        rows.iter()
            .any(|l| l.contains("[Account]") && l.contains("ada@proton.me · Lumo Plus")),
        "{rows:?}"
    );
}

fn call(id: &str, name: &str, title: &str, effect: Effect) -> ToolCallView {
    ToolCallView {
        id: id.into(),
        name: name.into(),
        title: title.into(),
        effect: Some(effect),
        args: serde_json::json!({}),
    }
}

const DIFF: &str = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,3 +1,3 @@\n pub fn add(a: i32, b: i32) -> i32 {\n-    a - b\n+    a + b\n }\n";

#[test]
fn welcome() {
    let mut t = Term::new(80, 16);
    insta::assert_snapshot!(t.text());
}

#[test]
fn yolo_shows_a_banner_and_warns_once() {
    let mut t = Term::new(100, 30);
    t.event(Event::ModeChanged { mode: Mode::Yolo });
    let screen = t.text();
    assert!(screen.contains("⚠ YOLO"), "{screen}");
    assert_eq!(
        screen.matches("can carry instructions").count(),
        1,
        "{screen}"
    );

    t.event(Event::ModeChanged { mode: Mode::Ask });
    assert!(!t.text().contains("⚠ YOLO"));

    t.event(Event::ModeChanged { mode: Mode::Yolo });
    let screen = t.text();
    assert!(screen.contains("⚠ YOLO"), "{screen}");
    assert_eq!(
        screen.matches("can carry instructions").count(),
        1,
        "{screen}"
    );
}

#[test]
fn conversation_with_code_and_tools() {
    let mut t = Term::new(80, 40);
    t.event(Event::User {
        text: "fix the add function in @src/lib.rs".into(),
        steer: false,
    });
    t.event(Event::Notice {
        message: "attached src/lib.rs".into(),
    });
    t.event(Event::AssistantStart);
    t.event(Event::Text {
        delta: "The **bug** is a flipped sign:\n\n```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n```\n\nFixing it now.".into(),
    });
    t.event(Event::AssistantEnd {
        text: String::new(),
    });
    let edit = call("c1", "filesystem__fs_edit", "src/lib.rs", Effect::Write);
    t.event(Event::ToolStarted {
        call: edit.clone(),
        auto: true,
    });
    t.event(Event::ToolFinished {
        call: edit,
        output: ToolOutput {
            content: "ok".into(),
            is_error: false,
            summary: "+1 −1".into(),
            detail: Some(Detail::Diff(DIFF.into())),
            files: vec![],
            saved: 0,
            traces: vec![],
            untrusted: None,
        },
        duration_ms: 3,
    });
    let bash = call("c2", "bash__run", "cargo test", Effect::Execute);
    t.event(Event::ToolStarted {
        call: bash.clone(),
        auto: true,
    });
    t.event(Event::ToolFinished {
        call: bash,
        output: ToolOutput {
            content: "ok".into(),
            is_error: false,
            summary: "exit 0 · 1.4s".into(),
            detail: Some(Detail::Output(
                "running 1 test\ntest adds ... ok\n\ntest result: ok. 1 passed".into(),
            )),
            files: vec![],
            saved: 0,
            traces: vec![],
            untrusted: None,
        },
        duration_ms: 1400,
    });
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());

    // The keyword and the identifier in the code block get different syntax colours.
    let kw = t.colours_of("pub fn add");
    assert_ne!(
        kw[0], kw[7],
        "`pub` should be coloured differently from `add`: {kw:?}"
    );
    assert!(kw.iter().all(|c| matches!(c, vt100::Color::Rgb(..))));
}

#[test]
fn approval_prompt_with_diff() {
    let mut t = Term::new(72, 24);
    t.event(Event::ToolPending {
        call: call("c1", "filesystem__fs_edit", "src/lib.rs", Effect::Write),
        preview: Some(Detail::Diff(DIFF.into())),
        warning: None,
        trust: false,
    });
    insta::assert_snapshot!(t.text());
    t.app.settle_prompt();
    t.key(KeyCode::Char('y'), KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Approve {
            call_id: "c1".into(),
            always: false
        }
    );
}

#[test]
fn file_completion_popup() {
    let mut t = Term::new(72, 20);
    t.app.set_files(
        "/work/demo".into(),
        FileIndex::from(&[
            "README.md",
            "src/main.rs",
            "src/lib.rs",
            "src/",
            "tests/main_test.rs",
        ]),
    );
    t.typ("explain @ma");
    insta::assert_snapshot!("file_popup_open", t.text());
    t.key(KeyCode::Down, KeyModifiers::NONE);
    t.key(KeyCode::Tab, KeyModifiers::NONE);
    t.typ("please");
    insta::assert_snapshot!("file_popup_accepted", t.text());
}

#[test]
fn command_completion_runs_on_enter() {
    let mut t = Term::new(72, 20);
    t.typ("/fo");
    insta::assert_snapshot!(t.text());
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Fork { rewind: None }
    );
}

/// The prompt's row counted up from the bottom of the screen, where the live region ends. Blank
/// rows count, since they hold ground the menu could have taken.
fn prompt_row_from_bottom(t: &mut Term) -> usize {
    let screen = t.text();
    let lines: Vec<&str> = screen.lines().collect();
    let at = lines
        .iter()
        .rposition(|l| l.contains('█'))
        .expect("no cursor on screen");
    lines.len() - at
}

#[test]
fn the_prompt_stays_put_as_the_completion_menu_types() {
    // Regression: the menu listed every match, so its height changed with each keystroke and the
    // prompt jumped up and down as the user typed `/`.
    let mut t = Term::new(72, 20);
    t.typ("/");
    let at = prompt_row_from_bottom(&mut t);
    for c in "mo".chars() {
        t.key(KeyCode::Char(c), KeyModifiers::NONE);
        assert_eq!(
            prompt_row_from_bottom(&mut t),
            at,
            "the prompt moved typing `{c}` into the menu"
        );
    }
    // Walking the menu doesn't move it either.
    t.key(KeyCode::Down, KeyModifiers::NONE);
    assert_eq!(
        prompt_row_from_bottom(&mut t),
        at,
        "the prompt moved on \u{2193}"
    );
}

#[test]
fn the_menu_keeps_its_rows_whatever_matches() {
    // The height comes from the slot, not the matches: typing narrows the list and ↑ scrolls into
    // it, and neither changes how many rows the menu takes. The menu's own rows are counted, since
    // the live region is clamped to the screen and wouldn't show the difference.
    let rows = |t: &mut Term| t.app.popup_rows_for_test(72, 24).len();
    let count = |t: &mut Term| t.app.popup_for_test().map(|p| p.items.len());
    let mut t = Term::sized(72, 24);
    t.typ("/");
    let all = count(&mut t).expect("menu open");
    let at = rows(&mut t);
    assert_eq!(
        at,
        crate::complete::MENU_ROWS,
        "the slot isn't its full height"
    );
    t.key(KeyCode::Char('m'), KeyModifiers::NONE);
    assert!(count(&mut t).unwrap() < all, "`/m` narrowed nothing");
    assert_eq!(rows(&mut t), at, "typing narrowed the menu's rows");
    for _ in 0..all + 2 {
        t.key(KeyCode::Down, KeyModifiers::NONE);
    }
    assert_eq!(rows(&mut t), at, "scrolling the menu changed its rows");
}

#[test]
fn the_prompt_stays_put_across_open_and_close() {
    // Regression: the slot holds its height while the menu is open, but typing a command out
    // fully (`/for` → `/fork`) or mistyping it (`/forx`) closed the menu, and the slot traded
    // places with the status line. Full screen pins that block to the last row, so the prompt
    // dropped several rows on the most common keystroke there is: the last letter of a command.
    let row = |t: &mut Term| {
        let (_, live, cursor) = t.app.view(72, 20);
        let at = cursor.expect("no cursor").0;
        live.len() - 1 - at
    };
    let mut t = Term::sized(72, 20);
    t.typ("/");
    let at = row(&mut t);
    // `/fork` is a real command, so the last letter is an exact match; `x` matches nothing.
    for c in "forkx".chars() {
        t.key(KeyCode::Char(c), KeyModifiers::NONE);
        assert_eq!(row(&mut t), at, "the prompt moved typing `{c}`");
    }
    for _ in 0..5 {
        t.key(KeyCode::Backspace, KeyModifiers::NONE);
        assert_eq!(row(&mut t), at, "the prompt moved on backspace");
    }
}

#[test]
fn the_prompt_stays_put_in_full_screen_too() {
    // The full-screen view pins the live block to the last row of the screen (`fullscreen.rs:168`
    // drains from the front when it overflows), so whatever the block's height is, the prompt moves
    // with it. Holding the block's height steady across open/close is therefore what keeps the
    // prompt still in full screen, and it is measured here rather than through a View, which owns
    // scroll state this test has no use for.
    //
    // Typing the last letter of a command is the common case: `/for` becomes `/fork`, the list
    // narrows to one, and the block must not shrink.
    let height = |t: &mut Term| {
        let (_, live, _) = t.app.view(72, 20);
        live.len()
    };
    let mut t = Term::sized(72, 20);
    t.typ("/");
    let at = height(&mut t);
    for c in "forkx".chars() {
        t.key(KeyCode::Char(c), KeyModifiers::NONE);
        assert_eq!(
            height(&mut t),
            at,
            "the live block changed height typing `{c}`"
        );
    }
    for _ in 0..5 {
        t.key(KeyCode::Backspace, KeyModifiers::NONE);
        assert_eq!(
            height(&mut t),
            at,
            "the live block changed height on backspace"
        );
    }
}

#[test]
fn the_menu_sits_above_the_prompt_in_full_screen() {
    // Full screen is the default and pins the live block to the last row, so a menu above the
    // prompt costs the prompt nothing — and it is what the user asked for.
    let order = |t: &mut Term| {
        let (_, live, cursor) = t.app.view(72, 20);
        let at = cursor.expect("no cursor").0;
        let menu = live
            .iter()
            .position(|l| crate::text::plain(l).contains("keys and commands"))
            .expect("no menu rows");
        (menu < at, live.len())
    };
    let mut fs = Term::sized(72, 20);
    // `App::fullscreen` is decided at start-up from `--inline`, not toggled at runtime.
    fs.app.fullscreen = true;
    fs.typ("/");
    let (above, with_menu) = order(&mut fs);
    assert!(above, "in full screen the menu should be above the prompt");
    // Inline keeps it below: its renderer anchors the live region at its top, so rows added above
    // the prompt would push it down when the menu opens.
    let mut inl = Term::sized(72, 20);
    inl.typ("/");
    let (above_inline, _) = order(&mut inl);
    assert!(!above_inline, "inline must keep the menu below the prompt");
    // Either way the block is the same height open as shut, which is the anti-jump guarantee.
    let mut bare = Term::sized(72, 20);
    bare.app.fullscreen = true;
    let (_, live, _) = bare.app.view(72, 20);
    assert_eq!(
        live.len(),
        with_menu,
        "opening the menu changed the block's height"
    );
    // Pin the layout: the menu's rows sit between the name rule and the prompt.
    let (commit, menu_live, menu_cursor) = fs.app.view(72, 20);
    assert!(commit.is_empty());
    assert!(
        menu_cursor.expect("no cursor").0 > 0,
        "cursor on the first row"
    );
    let plain: Vec<String> = menu_live.iter().map(crate::text::plain).collect();
    insta::assert_snapshot!("command_menu_full_screen", plain.join("\n"));
}

#[test]
fn the_menu_shrinks_on_a_short_terminal() {
    // A menu that kept all six rows on a 6-row terminal would show nothing but `+N more`, leaving
    // the keys to accept an item nobody can see. So the slot shrinks, and always shows the
    // selection, down to a terminal that fits one row.
    //
    // Every height, and every selection: the slot must never be overfilled at any pair, since the
    // prompt moves by exactly the overshoot, and the selection must survive the walk.
    for height in 1..=24usize {
        let mut t = Term::sized(72, height as u16);
        t.typ("/");
        let room = height
            .saturating_sub(4)
            .clamp(1, crate::complete::MENU_ROWS);
        let all = t.app.popup_for_test().unwrap().items.len();
        for step in 0..all {
            let rows = t.app.popup_rows_for_test(72, height);
            assert!(
                rows.len() <= room,
                "{height}-row terminal: {} rows in a slot of {room}",
                rows.len()
            );
            let p = t.app.popup_for_test().unwrap();
            let want = p.items[p.selected].label.clone();
            let shown: Vec<String> = rows.iter().map(crate::text::plain).collect();
            assert!(
                shown.iter().any(|l| l.contains(&want)),
                "{height}-row terminal, step {step}, hides `{want}`:\n{}",
                shown.join("\n")
            );
            t.key(KeyCode::Down, KeyModifiers::NONE);
        }
    }
    let mut t = Term::sized(72, 16);
    t.typ("/");
    insta::assert_snapshot!("command_menu_short_screen", t.text());
}

#[test]
fn the_menu_always_shows_what_it_will_accept() {
    // The window slides to hold the selection, so Tab and Enter can never take an item the user
    // can't see. Whatever is selected, its row is among the menu's rows on screen.
    let mut t = Term::sized(72, 16);
    t.typ("/");
    let all = t.app.popup_for_test().expect("menu open").items.len();
    for i in 0..all + 3 {
        let p = t.app.popup_for_test().unwrap();
        let want = p.items[p.selected].label.clone();
        let rows = t.menu_rows();
        assert!(
            rows.iter().any(|l| l.contains(&want)),
            "step {i}: selected `{want}` isn't on screen:\n{}",
            rows.join("\n")
        );
        t.key(KeyCode::Down, KeyModifiers::NONE);
    }
}

#[test]
fn alt_arrow_recalls_history_while_the_menu_is_open() {
    let mut t = Term::new(72, 20);
    t.typ("remember this")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    t.controls
        .try_recv()
        .expect("the message to reach the engine");
    t.typ("/mo");
    assert!(
        t.app.popup_for_test().is_some(),
        "typing /mo opened no menu"
    );
    t.key(KeyCode::Up, KeyModifiers::ALT);
    let after = t.text();
    assert!(
        after.contains("remember this"),
        "alt+up left the prompt as:\n{after}"
    );
    // The recalled text isn't a command, so the menu goes; plain ↓ then walks back to the `/mo`
    // draft, which brings it with it.
    t.key(KeyCode::Down, KeyModifiers::NONE);
    assert!(
        t.app.popup_for_test().is_some(),
        "no menu back on the /mo draft"
    );
}

#[test]
fn the_completion_menu_windows_to_a_fixed_number_of_rows() {
    let mut t = Term::new(72, 24);
    t.typ("/");
    insta::assert_snapshot!("command_menu_full", t.text());
    // Walking past the rows on screen scrolls the window rather than growing it.
    for _ in 0..9 {
        t.key(KeyCode::Down, KeyModifiers::NONE);
    }
    insta::assert_snapshot!("command_menu_scrolled", t.text());
    // Narrowing to one match keeps the same height: the row pads above the item, and the status
    // line stays the last row as it is with no menu at all.
    let mut one = Term::sized(72, 24);
    one.typ("/us");
    assert_eq!(one.app.popup_for_test().unwrap().items.len(), 1);
    insta::assert_snapshot!("command_menu_one_match", one.text());
}

#[test]
fn hunt_shows_its_status_or_how_to_set_it_up() {
    let mut t = Term::new(100, 24);
    t.typ("/hunt").key(KeyCode::Enter, KeyModifiers::NONE);
    insta::assert_snapshot!("hunt_not_set_up", t.text());

    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(root.path().join(".lumo")).unwrap();
    std::fs::write(
        root.path().join(".lumo/hunt.json"),
        r#"{"interval": "15m", "sources": [
            {"name": "shop-web", "server": "sentry", "tool": "list_issues"},
            {"name": "shop-api-logs", "server": "grafana", "tool": "query_loki_logs", "interval": "1h"}
        ]}"#,
    )
    .unwrap();
    let mut t = Term::new(100, 24);
    t.event(Event::Session {
        info: SessionInfo {
            root: root.path().to_path_buf(),
            ..info()
        },
    });
    t.typ("/hunt").key(KeyCode::Enter, KeyModifiers::NONE);
    insta::assert_snapshot!("hunt_status", t.text());
}

#[test]
fn skills_are_grouped_one_row_each() {
    use lumo_core::context::{Context, Scope, Skill, Template};
    let skill = |scope, name: &str, description: &str| Skill {
        scope,
        info: lumo_tools::SkillInfo {
            name: name.into(),
            description: description.into(),
            dir: Default::default(),
            builtin: &[],
        },
    };
    let mut t = Term::new(80, 24);
    t.app.set_context(Context {
        skills: vec![
            skill(
                Scope::Project,
                "mail-tests",
                "Testing guidelines for the Proton Mail and Calendar end-to-end tests. Use when \
                 writing, reviewing or debugging tests in tests/mail/ and tests/calendar/.",
            ),
            skill(
                Scope::Project,
                "a-skill-with-a-very-long-name-indeed",
                "Required workflow for every change to the Mail composer, including drafts, \
                 attachments, signatures and the editor itself, with the tests to add",
            ),
            skill(Scope::User, "chrome-extensions", ""),
            skill(
                Scope::Builtin,
                "lumo-config",
                "Set up Lumo Code itself. Preferred models, providers, mouse selection.",
            ),
        ],
        templates: vec![Template {
            scope: Scope::Project,
            name: "standup".into(),
            description: "Summarise yesterday's commits".into(),
            body: "Summarise $ARGUMENTS".into(),
        }],
        ..Default::default()
    });
    t.typ("/skills").key(KeyCode::Enter, KeyModifiers::NONE);
    let text = t.text();
    assert!(text.contains("Project skills  .lumo/skills · 2"), "{text}");
    assert!(!text.contains("Use when writing"), "{text}");
    insta::assert_snapshot!("skills", text);

    let mut empty = Term::new(80, 24);
    empty.app.set_context(Context::default());
    empty.typ("/skills").key(KeyCode::Enter, KeyModifiers::NONE);
    let text = empty.text();
    assert!(text.contains("Skills  none"), "{text}");
    assert!(text.contains("Prompt templates  none"), "{text}");
}

#[test]
fn plugins_add_to_the_status_line_band_and_pane() {
    use crate::mods::{Message, Update};
    let mut t = Term::new(100, 20);
    let web = crate::mods::test_plugin(
        "web",
        serde_json::json!({
            "pane": { "command": "true", "title": "Browser" },
            "band": { "command": "true", "max_lines": 1 },
            "commands": [{ "name": "browser", "args": "[url]",
                           "description": "open a browser beside this", "command": "true" }],
        }),
    );
    t.app.set_context(lumo_core::context::Context {
        plugins: vec![web],
        ..Default::default()
    });
    t.typ("/reload").key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(t.controls.try_recv().unwrap(), Control::Reload);
    let push = |t: &mut Term, m: serde_json::Value| {
        t.app.on_mod(Update::Message(
            serde_json::from_value::<Message>(m).unwrap(),
        ));
        t.frame();
    };
    push(
        &mut t,
        serde_json::json!({ "type": "status", "plugin": "web", "text": "🌐 2 tabs" }),
    );
    push(
        &mut t,
        serde_json::json!({ "type": "band", "plugin": "web",
                                     "lines": ["\x1b[1mlocalhost:3000\x1b[0m · 200", "hidden"] }),
    );
    push(
        &mut t,
        serde_json::json!({ "type": "toast", "text": "page loaded" }),
    );
    let screen = t.text();
    assert!(screen.contains(" · 🌐 2 tabs"), "{screen}");
    assert!(screen.contains("● page loaded"), "{screen}");
    assert!(screen.contains("localhost:3000 · 200"), "{screen}");
    assert!(!screen.contains("hidden"), "max_lines: {screen}");

    t.typ("/bro");
    let screen = t.text();
    assert!(
        screen.contains("/browser [url]") && screen.contains("open a browser beside this (web)"),
        "{screen}"
    );
    t.key(KeyCode::Char('u'), KeyModifiers::CONTROL);

    assert!(t.app.pane().is_none());
    t.key(KeyCode::Char('t'), KeyModifiers::CONTROL);
    assert_eq!(t.app.pane().unwrap().0, "Browser");
    assert!(t.text().contains("side panes show in full screen"));
    t.typ("/pane off").key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(t.app.pane().is_none());
    t.typ("/pane nope").key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(t.text().contains("no pane `nope`; there's web"));

    push(
        &mut t,
        serde_json::json!({ "type": "send", "plugin": "web",
                                     "text": "why is this button grey?" }),
    );
    assert!(t.text().contains("message from web"));
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::send("why is this button grey?")
    );
}

#[test]
fn the_status_line_says_when_privacy_mode_is_on() {
    let mut t = Term::new(100, 16);
    t.event(Event::Session {
        info: SessionInfo {
            privacy_guard: true,
            ..info()
        },
    });
    let on = "🔒 U2L · \u{1F6E1}\u{FE0F} Privacy mode on";
    assert!(t.text().contains(on), "{}", t.text());
    assert!(!t.text().contains("Advanced Privacy mode on"));
    t.event(Event::PrivacyChanged { on: false });
    let off = t.text();
    assert!(!off.contains(on), "{off}");
    assert!(off.contains("Privacy mode OFF"), "{off}");
    t.event(Event::PrivacyChanged { on: true });
    assert!(t.text().contains(on));
}

#[test]
fn privacy_mode_says_when_a_model_is_used() {
    let mut t = Term::start(
        110,
        16,
        false,
        SessionInfo {
            privacy_guard: true,
            privacy_ml: true,
            ..info()
        },
    );
    let text = t.text();
    assert!(
        text.contains("🔒 U2L · \u{1F6E1}\u{FE0F} Advanced Privacy mode on"),
        "{text}"
    );
    assert!(text.contains("Advanced Privacy mode on"), "{text}");
}

#[test]
fn rewind_restores_the_message() {
    let mut t = Term::new(72, 16);
    t.event(Event::Session {
        info: SessionInfo {
            id: "9a8b7c6d-0000-4000-8000-000000000000".into(),
            resumed: true,
            ..info()
        },
    });
    t.event(Event::Forked {
        from: "0f1e2d3c-0000-4000-8000-000000000000".into(),
        at: 6,
        text: Some("try it the other way".into()),
    });
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());
}

#[test]
fn narrow_terminal_wraps_with_gutters() {
    let mut t = Term::new(40, 20);
    t.event(Event::User {
        text: "please refactor the session module so that forks share the parent's storage".into(),
        steer: false,
    });
    t.event(Event::AssistantStart);
    t.event(Event::Text {
        delta: "> A quoted note that is long enough to wrap onto another row.\n\n- a list item that also wraps around the edge".into(),
    });
    t.event(Event::AssistantEnd {
        text: String::new(),
    });
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());
}

#[test]
fn splash_screen() {
    let mut t = Term::sized(100, 40);
    insta::assert_snapshot!(t.text());
    let ear = t.colours_of("▄▄");
    assert!(ear.iter().all(|c| matches!(c, vt100::Color::Rgb(..))));
}

#[test]
fn the_splash_cat_blinks_and_flicks_its_tail() {
    use std::time::Duration;
    let mut t = Term::sized(100, 40);
    let mut at = |ms: u64| {
        t.app.splash_shown_ago(Duration::from_millis(ms));
        t.frame();
        t.text()
    };
    let (still, blink, flick) = (at(1000), at(1550), at(2900));
    assert_ne!(still, blink, "the eyes should shut");
    assert_ne!(still, flick, "the tail should move");
    assert_ne!(blink, flick);
    assert_eq!(at(6100), still, "the loop should start again");
}

#[test]
fn start_up_notices_dont_stop_the_cat() {
    use std::time::Duration;
    let mut t = Term::sized(100, 40);
    t.event(Event::Notice {
        message: "MCP server `x`: couldn't connect".into(),
    });
    assert!(t.app.animating(), "a notice shouldn't freeze the splash");
    let mut at = |ms: u64| {
        t.app.splash_shown_ago(Duration::from_millis(ms));
        t.frame();
        t.text()
    };
    let (still, blink) = (at(1000), at(1550));
    assert_ne!(still, blink);
    assert!(still.contains("couldn't connect"), "{still}");

    t.typ("hi").key(KeyCode::Enter, KeyModifiers::NONE);
    t.event(Event::User {
        text: "hi".into(),
        steer: false,
    });
    t.event(Event::Idle);
    let after = t.text();
    assert_eq!(after.matches("couldn't connect").count(), 1, "{after}");
    let (cat, note, hi) = (
        after.find("[Version]").unwrap(),
        after.find("couldn't connect").unwrap(),
        after.find("▌ hi").unwrap(),
    );
    assert!(cat < note && note < hi, "{after}");
}

#[test]
fn the_splash_says_mcp_servers_are_connecting_until_they_are() {
    use lumo_core::mcp::{Origin, Server, Transport};
    let server = |name: &str| Server {
        name: name.into(),
        display_name: name.into(),
        origin: Origin::User,
        source: "mcp.json".into(),
        transport: Transport::Stdio {
            command: "true".into(),
            args: vec![],
            env: Default::default(),
            cwd: None,
            secret_env: vec![],
        },
        desktop: None,
        tools: Default::default(),
    };
    let (tx, _rx) = unbounded_channel();
    let mut app = App::new(tx, None);
    app.set_context(lumo_core::context::Context {
        mcp: vec![server("gitlab"), server("sentry")],
        ..Default::default()
    });
    app.set_size(100, 40);
    let context_row = |app: &mut App| {
        let (commit, live, _) = app.view(100, 40);
        (commit.iter().chain(live.iter()))
            .map(|l| crate::text::plain(l))
            .find(|l| l.contains("[Context]"))
            .unwrap_or_default()
    };
    app.on_event(Event::Session { info: info() });
    assert!(
        context_row(&mut app).contains("connecting 2 MCP servers…"),
        "{}",
        context_row(&mut app)
    );
    let mut connected = info();
    connected.mcp = vec!["gitlab".into()];
    app.on_event(Event::Session { info: connected });
    let row = context_row(&mut app);
    assert!(
        row.contains("1 MCP server") && !row.contains("connecting"),
        "{row}"
    );
    assert!(app.animating(), "the cat should keep going");
}

#[test]
fn the_splash_stays_live_until_something_else_is_shown() {
    let mut t = Term::sized(100, 40);
    assert!(t.app.animating(), "the cat should get ticks to blink");
    let before = t.text();
    t.typ("hi").key(KeyCode::Enter, KeyModifiers::NONE);
    t.event(Event::User {
        text: "hi".into(),
        steer: false,
    });
    t.event(Event::Idle);
    assert!(!t.app.animating());
    let after = t.text();
    assert_eq!(after.matches("[Version]").count(), 1);
    let cat = |s: &str| {
        s.lines()
            .filter(|l| l.contains('▀') || l.contains('▄'))
            .count()
    };
    assert_eq!(cat(&before), cat(&after));
    assert!(after.contains("▌ hi"), "{after}");
}

#[test]
fn pasting_an_image_and_long_text() {
    let mut t = Term::new(80, 20);
    t.typ("why does this fail?");
    t.app.attach_for_test(lumo_core::ImageRef {
        id: None,
        sha256: "ab".repeat(32),
        media_type: "image/png".into(),
        bytes: 186_000,
    });
    let log: String = (1..=30)
        .map(|i| format!("error[E{i:04}]: oops\n"))
        .collect();
    t.app.on_input(TermEvent::Paste(log.clone()));
    t.frame();
    insta::assert_snapshot!(t.text());

    // Backspace after a placeholder removes all of it.
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    t.app.on_input(TermEvent::Paste(log.clone()));
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    match t.controls.try_recv().unwrap() {
        Control::Send { text, images } => {
            assert_eq!(images.len(), 1);
            assert!(
                text.starts_with("why does this fail? [Image #1] "),
                "{text}"
            );
            assert!(
                text.contains(&format!("\">\n{log}\n</pasted id=\"")),
                "{text}"
            );
            assert!(!text.contains("[Pasted text"), "{text}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn modified_enter_inserts_a_newline_instead_of_submitting() {
    // Only covers the key handling; the terminal reports shift+enter distinctly only once the
    // kitty flags are pushed (see `TerminalGuard::enter`).
    let mut t = Term::new(80, 20);
    t.typ("first line");
    t.key(KeyCode::Enter, KeyModifiers::SHIFT);
    t.typ("second line");
    assert!(
        t.controls.try_recv().is_err(),
        "shift+enter must not submit"
    );
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::send("first line\nsecond line")
    );
}

#[test]
fn shift_enter_inserts_a_newline_while_the_completion_popup_is_open() {
    // Regression: the popup took shift+enter as a plain enter and ran the command (here /fork).
    let mut t = Term::new(72, 20);
    t.typ("/fo");
    t.key(KeyCode::Enter, KeyModifiers::SHIFT);
    t.typ("next");
    assert!(
        t.controls.try_recv().is_err(),
        "shift+enter must not run the command"
    );
    let screen = t.text();
    assert!(screen.contains("› /fo\n  next"), "{screen}");
}

#[test]
fn alt_enter_queues_rather_than_steers() {
    let mut t = Term::new(80, 20);
    t.event(Event::AssistantStart);
    t.typ("hold this");
    t.key(KeyCode::Enter, KeyModifiers::ALT);
    match t.controls.try_recv().unwrap() {
        Control::Queue { text, .. } => assert_eq!(text, "hold this"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn pending_messages_say_whether_they_steer_or_queue() {
    let mut t = Term::new(80, 20);
    t.event(Event::AssistantStart);
    t.event(Event::Queued {
        text: "use the other file".into(),
        steer: true,
    });
    t.event(Event::Queued {
        text: "then update the README".into(),
        steer: false,
    });
    let screen = t.text();
    assert!(
        screen.contains("↳ steering: use the other file"),
        "{screen}"
    );
    assert!(
        screen.contains("↳ queued: then update the README"),
        "{screen}"
    );
    // The agent drops pending steers on interrupt but still runs queued messages.
    t.event(Event::Interrupted);
    let screen = t.text();
    assert!(!screen.contains("steering:"), "{screen}");
    assert!(
        screen.contains("↳ queued: then update the README"),
        "{screen}"
    );
}

#[test]
fn a_resumed_session_shows_each_run_of_tool_calls_as_one_line() {
    let mut t = Term::new(100, 20);
    let tool = |name: &str, title: &str, files: &[&str]| Event::HistoryTool {
        name: name.into(),
        title: title.into(),
        summary: "exit 0 · 0.1s".into(),
        is_error: false,
        files: files.iter().map(|f| f.to_string()).collect(),
    };
    t.event(Event::History {
        role: "user".into(),
        text: "fix the player".into(),
    });
    t.event(tool(
        "bash__run",
        "python3 - <<'EOF'\nopen('x', 'w')\nEOF",
        &[],
    ));
    t.event(tool("bash__run", "grep -n wave src/style.css", &[]));
    t.event(tool(
        "filesystem__fs_edit",
        "src/Player.jsx",
        &["src/Player.jsx"],
    ));
    t.event(Event::History {
        role: "assistant".into(),
        text: "Done.".into(),
    });
    t.event(tool("bash__run", "npm test", &[]));
    t.event(Event::Idle);
    let screen = t.text();
    assert!(
        screen.contains("✓ 3 tool calls: 2 Bash, 1 Edit · changed src/Player.jsx"),
        "{screen}"
    );
    assert!(screen.contains("✓ Bash npm test  exit 0"), "{screen}");
    assert!(
        !screen.contains("grep") && !screen.contains("open("),
        "{screen}"
    );
}

/// A call that ran and finished: `name`'s tool, with one line of output, failed or not.
fn ran(id: &str, name: &str, title: &str, is_error: bool) -> [Event; 2] {
    let call = call(id, name, title, Effect::Read);
    [
        Event::ToolStarted {
            call: call.clone(),
            auto: true,
        },
        Event::ToolFinished {
            call,
            output: ToolOutput {
                content: "ok".into(),
                is_error,
                summary: if is_error { "exit 1" } else { "exit 0" }.into(),
                detail: Some(Detail::Output(format!("{id} said this\n"))),
                files: vec![],
                saved: 0,
                traces: vec![],
                untrusted: None,
            },
            duration_ms: 10,
        },
    ]
}

#[test]
fn a_run_of_calls_that_only_look_shows_as_one_line() {
    // Reads, searches, commands and fetches in a row collapse into
    // "Ran 2 shell commands, read 2 files"; the transcript (ctrl+o) still has every card.
    let mut t = Term::new(80, 24);
    t.event(Event::User {
        text: "why does the test fail?".into(),
        steer: false,
    });
    for e in [
        ran("a", "filesystem__fs_read", "src/lib.rs", false),
        ran("b", "bash__run", "cargo test", false),
        ran("c", "filesystem__fs_read", "src/main.rs", false),
    ]
    .into_iter()
    .flatten()
    {
        t.event(e);
    }
    // Still running: the line is live and keeps counting.
    let live = t.text();
    assert!(
        live.contains("✓ Read 2 files, ran 1 shell command  ctrl+o to show all"),
        "{live}"
    );
    let long = "cargo test -- adds --nocapture --test-threads 1 --skip one_that_is_slow --exact";
    for e in ran("d", "bash__run", long, false) {
        t.event(e);
    }
    assert!(t.text().contains("✓ Read 2 files, ran 2 shell commands"));
    // A failure joins the run, of any tool; a change that went through
    // ends it and keeps its card, and a lone call after it is counted too.
    for e in [
        ran("e", "bash__run", "cargo build", true),
        ran("g", "filesystem__fs_edit", "src/lib.rs", true),
        ran("h", "filesystem__fs_edit", "src/lib.rs", false),
        ran("f", "filesystem__fs_search", "fn add", false),
    ]
    .into_iter()
    .flatten()
    {
        t.event(e);
    }
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());

    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    let (rows, _) = t.app.overlay_view(80, 24).unwrap();
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(
        shown.contains("Bash cargo test -- adds")
            && shown.contains("--exact")
            && shown.contains("d said this"),
        "{shown}"
    );
}

#[test]
fn in_full_screen_a_click_unfolds_a_run_of_calls() {
    // The run's line folds and unfolds on a click, live and once committed.
    use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
    let (w, h) = (80, 24);
    let mut t = Term::new(w, h);
    t.app.fullscreen = true;
    t.app.clicks = true;
    let mut view = crate::fullscreen::View::default();
    let screen = |t: &mut Term, view: &mut crate::fullscreen::View| {
        let (lines, folds) = t.app.take_folded();
        view.push_folded(lines, folds);
        view.set_details(t.app.details());
        let (rows, _) = view.frame(t.app.live(w as usize, h as usize), w as usize, h as usize);
        rows.iter().map(|l| l.to_string()).collect::<Vec<_>>()
    };
    // Each click on its own column: two on one cell this quickly would be a double-click.
    let click = |t: &mut Term, view: &mut crate::fullscreen::View, row: usize, column: u16| {
        for kind in [
            MouseEventKind::Down(MouseButton::Left),
            MouseEventKind::Up(MouseButton::Left),
        ] {
            view.on_mouse(MouseEvent {
                kind,
                column,
                row: row as u16,
                modifiers: KeyModifiers::NONE,
            });
        }
        if view.take_live_click() {
            t.app.toggle_group();
        }
    };
    let find = |rows: &[String], text: &str| {
        rows.iter()
            .position(|r| r.contains(text))
            .unwrap_or_else(|| panic!("no {text:?} in {rows:#?}"))
    };
    t.event(Event::User {
        text: "look around".into(),
        steer: false,
    });
    // A longer command than a row and longer output than a card's preview: an unfolded run
    // shows both whole, as the transcript.
    let command = "cargo test --workspace -- --skip pages_is_the_default_and_a_ref --nocapture";
    let mut long = ran("b", "bash__run", command, false);
    if let Event::ToolFinished { output, .. } = &mut long[1] {
        output.detail = Some(Detail::Output(
            (1..=10).map(|i| format!("test {i} ok\n")).collect(),
        ));
    }
    for e in [ran("a", "filesystem__fs_read", "src/lib.rs", false), long]
        .into_iter()
        .flatten()
    {
        t.app.on_event(e);
    }

    // Live: the line says a click shows the calls with their output, and it does.
    let rows = screen(&mut t, &mut view);
    let at = find(&rows, "Read 1 file, ran 1 shell command  ▸ click to expand");
    assert!(!rows.iter().any(|r| r.contains("Bash cargo test")));
    click(&mut t, &mut view, at, 2);
    let rows = screen(&mut t, &mut view);
    assert!(rows[at].contains("▾ click to collapse"), "{rows:#?}");
    assert!(rows[at + 1].contains("✓ Read src/lib.rs"), "{rows:#?}");
    assert!(rows[at + 2].contains("│ a said this"), "{rows:#?}");
    assert!(rows[at + 3].contains("✓ Bash cargo test"), "{rows:#?}");
    assert!(rows[at + 4].contains("--nocapture"), "{rows:#?}");
    for i in 1..=10 {
        assert!(
            rows[at + 4 + i].contains(&format!("│ test {i} ok")),
            "{rows:#?}"
        );
    }
    assert!(
        !rows.iter().any(|r| r.contains("earlier lines")),
        "{rows:#?}"
    );
    // Anywhere in the run folds it, a call's row too.
    click(&mut t, &mut view, at + 2, 40);
    let rows = screen(&mut t, &mut view);
    assert!(rows[at].contains("▸ click to expand"), "{rows:#?}");
    click(&mut t, &mut view, at, 70);
    let rows = screen(&mut t, &mut view);
    assert!(rows[at].contains("▾ click to collapse"), "{rows:#?}");

    // Committed open, as it was left; a click folds it, another unfolds it.
    t.app.on_event(Event::Idle);
    let rows = screen(&mut t, &mut view);
    let at = find(&rows, "▾ click to collapse");
    assert!(rows[at + 3].contains("✓ Bash cargo test"), "{rows:#?}");
    click(&mut t, &mut view, at + 1, 4);
    let rows = screen(&mut t, &mut view);
    let at = find(&rows, "▸ click to expand");
    assert!(
        !rows.iter().any(|r| r.contains("Bash cargo test")),
        "{rows:#?}"
    );
    click(&mut t, &mut view, at, 6);
    let rows = screen(&mut t, &mut view);
    assert!(
        rows.iter().any(|r| r.contains("Bash cargo test")),
        "{rows:#?}"
    );
}

#[test]
fn in_full_screen_details_redraws_what_is_already_shown() {
    // Full screen keeps the conversation, so `/details` changes the cards already on screen,
    // not only the next ones: runs become each call's card with its output, and back.
    let (w, h) = (80, 30);
    let mut t = Term::new(w, h);
    t.app.fullscreen = true;
    t.app.clicks = true;
    let mut view = crate::fullscreen::View::default();
    let screen = |t: &mut Term, view: &mut crate::fullscreen::View| {
        let (lines, folds) = t.app.take_folded();
        view.push_folded(lines, folds);
        view.set_details(t.app.details());
        let (rows, _) = view.frame(t.app.live(w as usize, h as usize), w as usize, h as usize);
        rows.iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    };
    t.event(Event::User {
        text: "look around".into(),
        steer: false,
    });
    for e in [
        ran("a", "filesystem__fs_read", "src/lib.rs", false),
        ran("b", "bash__run", "cargo test", false),
        ran("m", "mcp-docs__search", "retries", false),
        ran("n", "mcp-docs__search", "backoff", false),
        // A plugin's tool, not one that looks: its own card, its output folded too.
        ran("c", "notes__search", "retries", false),
    ]
    .into_iter()
    .flatten()
    {
        t.app.on_event(e);
    }
    t.app.on_event(Event::Idle);
    let folded = screen(&mut t, &mut view);
    assert!(
        folded
            .contains("✓ Read 1 file, ran 1 shell command, called docs 2 times  ▸ click to expand"),
        "{folded}"
    );
    assert!(!folded.contains("said this"), "{folded}");

    t.typ("/details on").key(KeyCode::Enter, KeyModifiers::NONE);
    let shown = screen(&mut t, &mut view);
    for text in [
        "✓ Read src/lib.rs",
        "│ a said this",
        "✓ Bash cargo test",
        "│ b said this",
        "✓ docs·search",
        "│ m said this",
        "│ c said this",
    ] {
        assert!(shown.contains(text), "no {text:?} in\n{shown}");
    }
    assert!(!shown.contains("click to expand"), "{shown}");

    t.typ("/details off")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    let again = screen(&mut t, &mut view);
    assert!(
        again
            .contains("✓ Read 1 file, ran 1 shell command, called docs 2 times  ▸ click to expand")
    );
    assert!(!again.contains("said this"), "{again}");

    // A run that ran with details on collapses when they're turned off.
    t.typ("/details on").key(KeyCode::Enter, KeyModifiers::NONE);
    for e in [
        ran("d", "filesystem__fs_search", "fn add", false),
        ran("e", "filesystem__fs_search", "fn sub", false),
    ]
    .into_iter()
    .flatten()
    {
        t.app.on_event(e);
    }
    t.app.on_event(Event::Idle);
    let shown = screen(&mut t, &mut view);
    assert!(shown.contains("│ e said this"), "{shown}");
    t.typ("/details off")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    let again = screen(&mut t, &mut view);
    assert!(
        again.contains("✓ Searched for 2 patterns  ▸ click to expand"),
        "{again}"
    );
    assert!(!again.contains("said this"), "{again}");
}

#[test]
fn details_on_keeps_every_card() {
    let mut t = Term::new(80, 24);
    t.typ("/details on").key(KeyCode::Enter, KeyModifiers::NONE);
    for e in [
        ran("a", "filesystem__fs_read", "src/lib.rs", false),
        ran("b", "bash__run", "cargo test", false),
    ]
    .into_iter()
    .flatten()
    {
        t.event(e);
    }
    t.event(Event::Idle);
    let text = t.text();
    assert!(
        text.contains("Read src/lib.rs") && text.contains("b said this"),
        "{text}"
    );
    assert!(!text.contains("ctrl+o to show all"), "{text}");
}

#[test]
fn ctrl_o_toggles_a_transcript_with_tool_output_whole() {
    // Regression: ctrl+o printed the last output into the scrollback, again on every press. Now
    // it toggles a transcript of the session with every tool output whole.
    let mut t = Term::new(80, 24);
    t.event(Event::User {
        text: "run the tests".into(),
        steer: false,
    });
    let tool = |id: &str, title: &str, n: usize| Event::ToolFinished {
        call: call(id, "bash__run", title, Effect::Execute),
        output: ToolOutput {
            content: "ok".into(),
            is_error: false,
            summary: "exit 0 · 1.4s".into(),
            detail: Some(Detail::Output(
                (1..=n).map(|k| format!("{id} line {k}\n")).collect(),
            )),
            files: vec![],
            saved: 0,
            traces: vec![],
            untrusted: None,
        },
        duration_ms: 1400,
    };
    t.event(tool("first", "cargo test", 30));
    t.event(tool("second", "cargo build", 3));
    t.event(Event::Idle);
    let before = t.text();
    assert!(
        !before.contains("first line 1\n"),
        "the card in the scrollback is shortened"
    );
    assert!(t.app.overlay_view(80, 24).is_none());

    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    let (rows, _) = t.app.overlay_view(80, 24).expect("the transcript is open");
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(shown.starts_with("── Transcript · lines "), "{shown}");
    assert!(
        shown.contains("second line 3"),
        "it opens at the end: {shown}"
    );

    // Scrolled to the top, the first card's output is there whole, with the user's message.
    t.key(KeyCode::Char('g'), KeyModifiers::NONE);
    let (rows, _) = t.app.overlay_view(80, 24).unwrap();
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(
        shown.contains("run the tests") && shown.contains("first line 1\n"),
        "{shown}"
    );

    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    assert!(
        t.app.overlay_view(80, 24).is_none(),
        "ctrl+o again closes it"
    );
    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    t.key(KeyCode::Esc, KeyModifiers::NONE);
    assert!(t.app.overlay_view(80, 24).is_none(), "and so does esc");
    assert_eq!(
        t.text(),
        before,
        "nothing was printed into the conversation"
    );
}

#[test]
fn rename_names_the_session_above_the_prompt_and_in_the_tab_title() {
    let mut t = Term::new(100, 20);
    assert_eq!(
        t.app.terminal_title().as_deref(),
        Some("✦ Lumo · demo"),
        "the folder, unnamed"
    );
    t.typ("/rename waveform fix");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Rename {
            name: Some("waveform fix".into())
        }
    );
    t.event(Event::Renamed {
        name: Some("waveform fix".into()),
    });
    let screen = t.text();
    assert!(screen.contains("session named “waveform fix”"), "{screen}");
    // On the rule above the editor, at its right end, and not in the status line.
    let rule = screen
        .lines()
        .find(|l| l.contains("waveform fix") && l.starts_with('─'))
        .unwrap_or_else(|| panic!("no named rule: {screen}"));
    assert!(rule.ends_with(" waveform fix ──"), "{rule:?}");
    assert_eq!(rule.chars().count(), 100);
    assert!(
        t.app
            .status_line(100)
            .to_string()
            .starts_with("lumo-lite · ask")
    );
    assert_eq!(
        t.app.terminal_title().as_deref(),
        Some("✦ Lumo · waveform fix")
    );

    t.typ("/rename -");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Rename { name: None }
    );
    t.event(Event::Renamed { name: None });
    assert!(
        !t.text()
            .lines()
            .any(|l| l.starts_with('─') && l.contains("waveform"))
    );
    assert_eq!(t.app.terminal_title().as_deref(), Some("✦ Lumo · demo"));
}

#[test]
fn the_tab_title_shows_whether_lumo_works_needs_you_or_waits() {
    let mut t = Term::new(80, 24);
    // A terminal that reports focus, with Lumo in front.
    t.app.on_input(crossterm::event::Event::FocusGained);
    assert_eq!(t.app.status(), crate::app::Status::Idle);
    t.event(Event::AssistantStart);
    let title = t.app.terminal_title().unwrap();
    assert_eq!(t.app.status(), crate::app::Status::Working);
    assert!(
        ["✧", "✦", "✶", "✷", "✸"]
            .iter()
            .any(|s| title.starts_with(&format!("{s} Lumo · demo"))),
        "{title}"
    );
    let run = call("c1", "bash__run", "cargo test", Effect::Execute);
    t.event(Event::ToolPending {
        call: run.clone(),
        preview: None,
        warning: None,
        trust: false,
    });
    assert_eq!(t.app.terminal_title().as_deref(), Some("✱ Lumo · demo"));
    t.key(KeyCode::Char('y'), KeyModifiers::NONE);
    t.event(Event::ToolStarted {
        call: run,
        auto: false,
    });
    assert_eq!(t.app.status(), crate::app::Status::Working);
    t.event(Event::Idle);
    assert_eq!(t.app.terminal_title().as_deref(), Some("✦ Lumo · demo"));

    // A turn that ends while the terminal is behind another window is unread until it's back.
    t.app.on_input(crossterm::event::Event::FocusLost);
    t.event(Event::AssistantStart);
    t.event(Event::Idle);
    assert_eq!(t.app.terminal_title().as_deref(), Some("✺ Lumo · demo"));
    t.app.on_input(crossterm::event::Event::FocusGained);
    assert_eq!(t.app.terminal_title().as_deref(), Some("✦ Lumo · demo"));

    // Watched, it's seen at once.
    t.event(Event::AssistantStart);
    t.event(Event::Idle);
    assert_eq!(t.app.status(), crate::app::Status::Idle);
}

#[test]
fn without_focus_reports_a_finished_turn_is_unread_until_a_key() {
    let mut t = Term::new(80, 24);
    t.event(Event::Idle);
    assert_eq!(t.app.status(), crate::app::Status::Idle, "not at startup");
    t.event(Event::AssistantStart);
    t.event(Event::Idle);
    assert_eq!(t.app.terminal_title().as_deref(), Some("✺ Lumo · demo"));
    t.key(KeyCode::Char('x'), KeyModifiers::NONE);
    assert_eq!(t.app.status(), crate::app::Status::Idle);
}

#[test]
fn notes_to_the_model_are_in_the_transcript_only() {
    let mut t = Term::new(80, 24);
    t.event(Event::User {
        text: "red".into(),
        steer: false,
    });
    t.event(Event::Note {
        text: "Your last reply asked the user to choose.".into(),
    });
    t.event(Event::Idle);
    assert!(!t.text().contains("note to the model"), "{}", t.text());
    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    let (rows, _) = t.app.overlay_view(80, 24).expect("the transcript is open");
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(
        shown.contains("· note to the model: Your last reply asked the user to choose."),
        "{shown}"
    );
}

#[test]
fn bang_switches_to_shell_mode_and_runs_the_command() {
    let mut t = Term::new(80, 20);
    t.typ("!");
    let screen = t.text();
    assert!(
        screen.lines().any(|l| l.starts_with("! ")
            && l.contains("shell command · Lumo sees its output and replies")),
        "{screen}"
    );
    // A path is a command here, not a slash command.
    t.typ("/usr/bin/env");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Shell {
            command: "/usr/bin/env".into()
        }
    );
    assert!(
        !t.text().contains("shell command ·"),
        "back to a normal prompt"
    );

    // Backspace on an empty shell prompt leaves the mode.
    t.event(Event::Idle);
    t.typ("!");
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    t.typ("hello");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(t.controls.try_recv().unwrap(), Control::send("hello"));
}

#[test]
fn a_shell_command_waits_for_the_turn_to_end() {
    let mut t = Term::new(80, 20);
    t.typ("go");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    t.controls.try_recv().unwrap();
    t.typ("!ls");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(t.controls.try_recv().is_err(), "nothing sent while working");
    assert!(
        t.text().contains("a shell command runs between turns"),
        "{}",
        t.text()
    );
}

#[test]
fn deleting_the_placeholder_drops_the_image() {
    let mut t = Term::new(80, 20);
    t.app.attach_for_test(lumo_core::ImageRef {
        id: None,
        sha256: "cd".repeat(32),
        media_type: "image/jpeg".into(),
        bytes: 2048,
    });
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    t.typ("never mind");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(t.controls.try_recv().unwrap(), Control::send("never mind"));
}

#[tokio::test]
async fn review_a_real_session_and_send_comments() {
    let _home = lumo_tools::testing::test_home();
    let root = tempfile::tempdir().unwrap();
    std::fs::write(
        root.path().join("calc.py"),
        "def add(a, b):\n    return a - b\n",
    )
    .unwrap();
    let mut h = lumo_core::spawn(
        lumo_core::AgentConfig {
            rate_limit_retries: 0,
            root: root.path().to_path_buf(),
            provider: std::sync::Arc::new(lumo_llm::MockProvider::instant()),
            model: "mock".into(),
            registry: lumo_tools::Registry::builtin(),
            mode: Mode::AutoEdit,
            system_prompt: "sys".into(),
            reasoning: false,
            server_tools: vec![],
            hooks: Default::default(),
            permissions: lumo_core::Rules::new(),
            harness: "lumo".into(),
            terse: false,
            reload: None,
            budget: None,
        },
        None,
    )
    .unwrap();

    let (tx, mut controls) = unbounded_channel();
    let mut app = App::new(tx, None);
    let pump = |app: &mut App, h: &mut lumo_core::AgentHandle| {
        let mut idle = false;
        while let Ok(e) = h.events.try_recv() {
            idle |= matches!(e, Event::Idle);
            app.on_event(e);
        }
        idle
    };
    let settle = async |app: &mut App, h: &mut lumo_core::AgentHandle| {
        for _ in 0..500 {
            if pump(app, h) {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        panic!("agent never went idle");
    };
    settle(&mut app, &mut h).await;
    h.controls
        .send(Control::send(
            r#"!tool filesystem__fs_edit {"path":"calc.py","old_string":"a - b","new_string":"a + b"}"#,
        ))
        .unwrap();
    settle(&mut app, &mut h).await;
    assert!(app.status_line(80).to_string().contains("Δ 1 file"));

    let key = |app: &mut App, c: KeyCode| {
        app.on_input(TermEvent::Key(KeyEvent::new(c, KeyModifiers::NONE)))
    };
    app.on_input(TermEvent::Key(KeyEvent::new(
        KeyCode::Char('r'),
        KeyModifiers::CONTROL,
    )));
    let (rows, _) = app.overlay_view(100, 20).expect("review is open");
    let text: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(text.contains("calc.py"), "{text}");
    assert!(
        text.contains("-     return a - b") && text.contains("+     return a + b"),
        "{text}"
    );

    for c in [
        KeyCode::Char('n'),
        KeyCode::Char('j'),
        KeyCode::Char('j'),
        KeyCode::Char('j'),
        KeyCode::Char('c'),
    ] {
        key(&mut app, c);
    }
    for c in "use operator.add".chars() {
        key(&mut app, KeyCode::Char(c));
    }
    key(&mut app, KeyCode::Enter);
    key(&mut app, KeyCode::Char('q'));
    key(&mut app, KeyCode::Char('y'));
    assert!(app.overlay_view(100, 20).is_none());
    let Control::Send { text, .. } = controls.try_recv().unwrap() else {
        panic!("expected the review to be sent");
    };
    assert!(
        text.contains("calc.py:2") && text.contains("> use operator.add"),
        "{text}"
    );
    h.controls.send(Control::Shutdown).unwrap();
}

#[test]
fn prompt_templates_are_commands() {
    use lumo_core::context::{Context, Scope, Skill, Template};
    let (tx, controls) = unbounded_channel();
    let mut app = App::new(tx, None);
    app.set_context(Context {
        memory: vec![lumo_core::context::Memory {
            scope: Scope::Project,
            path: "/work/demo/.lumo/memory.md".into(),
            text: "- tests: cargo nextest run".into(),
        }],
        skills: vec![Skill {
            scope: Scope::Project,
            info: lumo_tools::SkillInfo {
                name: "release".into(),
                description: "Cut a release".into(),
                dir: "/work/demo/.lumo/skills/release".into(),
                builtin: &[],
            },
        }],
        templates: vec![Template {
            scope: Scope::Project,
            name: "fix-issue".into(),
            description: "Fix a GitHub issue".into(),
            body: "Fix issue #$1 and add a regression test.".into(),
        }],
        ..Default::default()
    });
    let mut t = Term {
        app,
        screen: Screen::new(Vec::new()),
        vt: vt100::Parser::new(16, 80, 1000),
        controls,
        cols: 80,
        rows: 16,
    };
    t.event(Event::Session { info: info() });
    t.event(Event::Idle);
    t.typ("/fi");
    insta::assert_snapshot!(t.text());
    t.key(KeyCode::Tab, KeyModifiers::NONE);
    t.typ("123");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::send("Fix issue #123 and add a regression test.")
    );
}

#[test]
fn dangerous_command_is_double_checked() {
    let mut t = Term::new(72, 14);
    t.event(Event::ToolPending {
        call: call("c1", "bash__run", "rm -rf target", Effect::Execute),
        preview: None,
        warning: Some("deletes files recursively without asking".into()),
        trust: false,
    });
    insta::assert_snapshot!(t.text());
}

#[test]
fn untrusted_content_in_yolo_offers_to_trust_the_session() {
    let why = "can send data out, after this session read untrusted content (web__fetch) that \
               could be steering it";
    for trust in [true, false] {
        let mut t = Term::new(140, 14);
        t.event(Event::ToolPending {
            call: call("c1", "bash__run", "cargo build", Effect::Execute),
            preview: None,
            warning: Some(why.into()),
            trust,
        });
        let text = t.text();
        assert!(text.contains("⚠ this can send data out"), "{text}");
        assert_eq!(
            text.contains("trust what was read; stop asking in yolo this session"),
            trust,
            "{text}"
        );
        assert!(!text.contains("always allow"), "{text}");
    }
}

#[test]
fn mcp_calls_fold_into_one_line_per_run() {
    let mut t = Term::new(100, 24);
    for (id, name) in [
        ("a", "mcp-atlassian__executeRead"),
        ("b", "mcp-grafana__alerting_rules_read"),
        ("c", "mcp-grafana__grafana_api_request"),
        ("d", "skills__load"),
        ("e", "mcp-slack__slack_list_user_channels"),
        ("f", "mcp-grafana__alerting_rules_read"),
        ("g", "mcp-slack__slack_read_channel"),
    ] {
        for e in ran(id, name, "x", false) {
            t.event(e);
        }
    }
    t.event(Event::Idle);
    let text = t.text();
    assert!(
        text.contains(
            "✓ Called atlassian once, grafana 3 times, loaded 1 skill, called slack 2 times"
        ),
        "{text}"
    );
    assert!(!text.contains("said this"), "{text}");
}

#[test]
fn mcp_calls_that_change_something_keep_their_card() {
    let mut t = Term::new(100, 24);
    for e in ran("a", "mcp-slack__slack_read_channel", "x", false) {
        t.event(e);
    }
    let post = call(
        "b",
        "mcp-slack__slack_send_message",
        "slack: slack_send_message",
        Effect::Execute,
    );
    t.event(Event::ToolStarted {
        call: post.clone(),
        auto: false,
    });
    t.event(Event::ToolFinished {
        call: post,
        output: ToolOutput {
            content: "ok".into(),
            is_error: false,
            summary: "sent".into(),
            detail: Some(Detail::Output("posted to #team\n".into())),
            files: vec![],
            saved: 0,
            traces: vec![],
            untrusted: None,
        },
        duration_ms: 10,
    });
    t.event(Event::Idle);
    let text = t.text();
    assert!(text.contains("✓ Called slack once"), "{text}");
    assert!(!text.contains("slack 2 times"), "{text}");
    assert!(text.contains("slack_send_message"), "{text}");
}

#[test]
fn long_mcp_results_preview_in_a_few_rows() {
    let mut t = Term::new(80, 20);
    // Output is folded by default; `/details on` shows the preview this test is about.
    t.typ("/details on").key(KeyCode::Enter, KeyModifiers::NONE);
    let json = format!(
        "{{\"results\": \"# Search Results for: lumo-code\\n\\n## Result 1 of 6\\nChannel: #thanks {}\"}}",
        "text ".repeat(400)
    );
    let text = format!(
        "{json}\nsecond line\nthird line\nfourth line {}",
        "x".repeat(200)
    );
    let mut search = call(
        "c1",
        "mcp-slack__slack_search_public",
        "slack: slack_search_public {\"keywords\":\"lumo-code\"}",
        Effect::Read,
    );
    search.args = serde_json::json!({"keywords": "lumo-code", "limit": 5});
    t.event(Event::ToolFinished {
        call: search,
        output: ToolOutput::ok(json, "done · 0.5s").with_detail(Detail::Output(text)),
        duration_ms: 500,
    });
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());
}

#[test]
fn questions_offer_options_and_other() {
    let mut t = Term::new(80, 24);
    let questions = lumo_core::ask::parse(&serde_json::json!({"questions": [
        {"id": "proj", "prompt": "Which Jira projects should the hunt watch?", "multiple": true,
         "options": [{"id": "lumo", "label": "LUMO · Lumo web (412 open)"},
                     {"id": "andr", "label": "ANDR · Android (87 open)"}]},
        {"id": "sev", "prompt": "Alert from which severity?",
         "options": [{"label": "warning"}, {"label": "critical"}]}
    ]}))
    .unwrap();
    let ask = call(
        "q1",
        "user__ask",
        "Which Jira projects should the hunt watch?",
        Effect::Read,
    );
    t.event(Event::Question {
        call: ask.clone(),
        questions,
    });
    t.key(KeyCode::Char(' '), KeyModifiers::NONE);
    t.typ("only bugs");
    insta::assert_snapshot!(t.text());
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    t.key(KeyCode::Down, KeyModifiers::NONE);
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    match t.controls.try_recv().unwrap() {
        Control::Answer { call_id, answers } => {
            assert_eq!(call_id, "q1");
            assert_eq!(answers[0].picked, ["lumo"]);
            assert_eq!(answers[0].other.as_deref(), Some("only bugs"));
            assert_eq!(answers[1].picked, ["2"]);
        }
        other => panic!("{other:?}"),
    }
    // Done: every question with its answer, wrapped, here and in the
    // transcript.
    t.event(Event::ToolFinished {
        call: ask.clone(),
        output: ToolOutput::ok("Q: …", "LUMO · Lumo web (412 open), only bugs · critical"),
        duration_ms: 0,
    });
    t.event(Event::Idle);
    insta::assert_snapshot!("questions_answered", t.text());
    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    let (rows, _) = t.app.overlay_view(80, 24).unwrap();
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(
        shown.contains("· Alert from which severity? → critical"),
        "{shown}"
    );
}

#[test]
fn skipped_or_interrupted_questions_show_what_was_asked() {
    let questions = || {
        lumo_core::ask::parse(&serde_json::json!({"questions": [
            {"id": "sev", "prompt": "Alert from which severity?",
             "options": [{"label": "warning"}, {"label": "critical"}]}
        ]}))
        .unwrap()
    };
    let ask = call(
        "q1",
        "user__ask",
        "Alert from which severity?",
        Effect::Read,
    );
    // Skipped with esc: the engine reports it skipped.
    let mut t = Term::new(80, 24);
    t.event(Event::Question {
        call: ask.clone(),
        questions: questions(),
    });
    t.key(KeyCode::Esc, KeyModifiers::NONE);
    t.event(Event::ToolFinished {
        call: ask.clone(),
        output: ToolOutput::ok("The user skipped these questions.", "skipped"),
        duration_ms: 0,
    });
    let text = t.text();
    assert!(text.contains("⊘ You skipped Lumo's questions"), "{text}");
    assert!(
        text.contains("· Alert from which severity? (warning / critical)"),
        "{text}"
    );
    // Interrupted: no result comes, and it shows the same.
    let mut t = Term::new(80, 24);
    t.event(Event::Question {
        call: ask,
        questions: questions(),
    });
    t.event(Event::Interrupted);
    let text = t.text();
    assert!(text.contains("⊘ You skipped Lumo's questions"), "{text}");
    assert!(
        text.contains("· Alert from which severity? (warning / critical)"),
        "{text}"
    );
}

#[test]
fn tables_line_up_and_fit_the_terminal() {
    let mut t = Term::new(80, 30);
    // The real app knows its width, and fits tables to it.
    t.app.set_size(80, 30);
    t.event(Event::AssistantStart);
    t.event(Event::Text {
        delta: "**Confirmed errors**\n\n\
| Line | Claim | Reality |\n\
|---:|---|---|\n\
| 48 | `base: './'` | `vite.config.js:40` → `base: \"/\"`, and the comment there says it *was* `\"./\"` and had to change. |\n\
| 140 | \"`dist-audio/` is 5 GB\" | Same file says ~5.8 GB at L95, and `du` agrees. |\n\
| 29–34 | build \"copies waveforms\" | Omits two real build stages. |\n\nThat's all."
            .into(),
    });
    t.event(Event::AssistantEnd {
        text: String::new(),
    });
    t.event(Event::Idle);
    insta::assert_snapshot!(t.text());
}

#[test]
fn the_spinner_phrase_moves_on_during_a_long_turn() {
    let mut t = Term::new(80, 24);
    let phrase = |t: &mut Term| {
        t.frame();
        let text = t.text();
        let line = text
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{} ", SPINNER[0])))
            .unwrap_or_else(|| panic!("no spinner in\n{text}"))
            .to_string();
        line.rsplit_once(" · ").unwrap().0.to_string()
    };
    let in_list = |p: &str| crate::theme::WORKING.iter().position(|w| *w == p).unwrap();
    let after = |i: usize, n: usize| crate::theme::WORKING[(i + n) % crate::theme::WORKING.len()];

    t.typ("fix the build")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    let first = in_list(&phrase(&mut t));
    // Under 12 seconds in, it keeps the same phrase.
    t.app.turn_started_ago(std::time::Duration::from_secs(11));
    assert_eq!(phrase(&mut t), crate::theme::WORKING[first]);
    // Then it moves on every 12 seconds, even 14 minutes in.
    t.app.turn_started_ago(std::time::Duration::from_secs(12));
    assert_eq!(phrase(&mut t), after(first, 1));
    t.app.turn_started_ago(std::time::Duration::from_secs(866));
    assert_eq!(phrase(&mut t), after(first, 866 / 12));

    // The next turn starts on the phrase after the last one shown, not one already seen.
    t.event(Event::Idle);
    t.typ("and the tests")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(phrase(&mut t), after(first, 866 / 12 + 1));
}

#[test]
fn usage_says_how_much_the_server_cached() {
    let mut t = Term::new(100, 30);
    t.event(Event::Usage {
        usage: lumo_llm::Usage {
            prompt_tokens: Some(40_000),
            completion_tokens: Some(50),
            prompt_tokens_details: Some(lumo_llm::PromptTokensDetails {
                cached_tokens: Some(30_000),
            }),
            ..Default::default()
        },
    });
    t.typ("/usage").key(KeyCode::Enter, KeyModifiers::NONE);
    let text = t.text();
    assert!(
        text.contains("cached            30.0k of the 40.0k in were cached by the server (75%)"),
        "{text}"
    );
}

#[test]
fn diffs_number_their_lines_and_divide_hunks() {
    let d = "--- a/x.txt\n+++ b/x.txt\n@@ -1,2 +1,2 @@\n keep\n-old\n+new\n@@ -98,1 +98,2 @@ fn tail\n end\n+added";
    let rows = crate::app::App::diff_rows(d, 30);
    assert_eq!(rows[0].trim_end(), "      1   keep");
    assert_eq!(rows[1].trim_end(), "      2 - old");
    assert_eq!(rows[2].trim_end(), "      2 + new");
    assert_eq!(rows[3].trim_end(), "        ⋯ line 98 · fn tail");
    assert_eq!(rows[4].trim_end(), "     98   end");
    assert_eq!(rows[5].trim_end(), "     99 + added");
    // Changed rows are tinted across the row, so they're padded to the width.
    assert_eq!(unicode_width::UnicodeWidthStr::width(rows[5].as_str()), 30);
    assert!(!rows[0].ends_with(' '), "unchanged rows aren't padded");
}

/// Writes the diff preview, with its real colours, as HTML: `LUMO_DIFF_HTML=out.html cargo
/// test -p lumo-tui diff_preview_html -- --ignored`. For checking the palette by eye.
#[test]
#[ignore]
fn diff_preview_html() {
    use ratatui::style::Color;
    let d = "--- a/.lumo/hunt.json\n+++ b/.lumo/hunt.json\n@@ -32,4 +32,12 @@\n       \"project\": \"ios-lumo\",\n       \"stats_period\": \"14d\"\n     }\n-  }\n+  },\n+  {\n+    \"name\": \"zendesk-requests\",\n+    \"kind\": \"signals\",\n+    \"interval\": \"1h\"\n+  }\n@@ -80,2 +88,2 @@ \"discover\"\n   \"digest\": {\n-    \"every\": \"14d\"\n+    \"every\": \"7d\"";
    let css = |c: Option<Color>| match c {
        Some(Color::Rgb(r, g, b)) => format!("#{r:02x}{g:02x}{b:02x}"),
        _ => "inherit".into(),
    };
    let mut html = String::from(
        "<!doctype html><meta charset=utf-8><body style='margin:0;font:14px/1.45 Menlo,monospace'>",
    );
    for (light, page, fg) in [(true, "#ffffff", "#1d1d1f"), (false, "#16161d", "#e7e5f0")] {
        crate::theme::set_light(light);
        html.push_str(&format!(
            "<pre style='margin:0;padding:12px;background:{page};color:{fg}'>"
        ));
        for line in crate::app::App::diff_rows_styled(d, 72) {
            for s in line.spans {
                let mut st = format!("color:{};background:{}", css(s.style.fg), css(s.style.bg));
                if s.style
                    .add_modifier
                    .contains(ratatui::style::Modifier::BOLD)
                {
                    st.push_str(";font-weight:bold");
                }
                if s.style.add_modifier.contains(ratatui::style::Modifier::DIM) {
                    st.push_str(";opacity:.6");
                }
                let t = s.content.replace('&', "&amp;").replace('<', "&lt;");
                html.push_str(&format!("<span style='{st}'>{t}</span>"));
            }
            html.push('\n');
        }
        html.push_str("</pre>");
    }
    std::fs::write(std::env::var("LUMO_DIFF_HTML").unwrap(), html).unwrap();
}

#[test]
fn a_message_from_another_session_reaches_the_model_marked_as_theirs() {
    use crate::mods::{Message, Update};
    let mut t = Term::new(80, 24);
    let push = |t: &mut Term, m: serde_json::Value| {
        t.app.on_mod(Update::Message(
            serde_json::from_value::<Message>(m).unwrap(),
        ));
        t.frame();
    };
    let letter = serde_json::json!({ "type": "peer", "from": "api [abc123]", "exposed": [],
                                     "text": "migration done\nrebase on main" });
    push(&mut t, letter.clone());
    let Control::Send { text, .. } = t.controls.try_recv().unwrap() else {
        panic!("not a send")
    };
    assert_eq!(
        lumo_core::peers::unwrap(&text),
        Some(("api [abc123]", "migration done\nrebase on main"))
    );
    t.event(Event::User { text, steer: false });
    let screen = t.text();
    assert!(screen.contains("✉ from api [abc123]"), "{screen}");
    assert!(screen.contains("rebase on main"), "{screen}");
    assert!(!screen.contains("peer-message"), "{screen}");
    t.event(Event::Idle);

    // The same message again soon is a loop between sessions, and goes.
    push(&mut t, letter);
    assert!(t.controls.try_recv().is_err());

    // Without approvals, the user passes messages on.
    t.event(Event::ModeChanged { mode: Mode::Yolo });
    push(
        &mut t,
        serde_json::json!({ "type": "peer", "from": "api [abc123]", "text": "run the deploy" }),
    );
    assert!(t.controls.try_recv().is_err());
    assert!(
        t.text()
            .contains("held a message from api [abc123]: run the deploy")
    );
    t.typ("/peers accept")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    // It doesn't say what its sender read, so this session counts as having read it.
    assert_eq!(
        t.controls.try_recv().unwrap(),
        Control::Exposed {
            source: "peer session api [abc123]".into()
        }
    );
    let Control::Send { text, .. } = t.controls.try_recv().unwrap() else {
        panic!("not a send")
    };
    assert_eq!(lumo_core::peers::unwrap(&text).unwrap().1, "run the deploy");

    // Accepted from now on, in yolo mode too.
    push(
        &mut t,
        serde_json::json!({ "type": "peer", "from": "api [abc123]", "text": "and the tests",
                           "exposed": [] }),
    );
    assert!(matches!(t.controls.try_recv(), Ok(Control::Send { .. })));

    // Held whatever the mode, until dropped.
    t.event(Event::ModeChanged { mode: Mode::Ask });
    t.typ("/peers hold").key(KeyCode::Enter, KeyModifiers::NONE);
    push(
        &mut t,
        serde_json::json!({ "type": "peer", "from": "api [abc123]", "text": "and again" }),
    );
    assert!(t.controls.try_recv().is_err());
    t.typ("/peers").key(KeyCode::Enter, KeyModifiers::NONE);
    let screen = t.text();
    assert!(
        screen.contains("Held (1)") && screen.contains("  api [abc123]: and again"),
        "{screen}"
    );
    t.typ("/peers drop").key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(t.text().contains("dropped 1 held message"));
    assert!(t.controls.try_recv().is_err());
    t.typ("/peers auto").key(KeyCode::Enter, KeyModifiers::NONE);

    // A session that went idle, as asked: the model hears it from that session.
    push(
        &mut t,
        serde_json::json!({ "type": "peer_idle", "from": "web [def456]" }),
    );
    let Control::Send { text, .. } = t.controls.try_recv().unwrap() else {
        panic!("not a send")
    };
    assert_eq!(lumo_core::peers::unwrap(&text).unwrap().0, "web [def456]");
    assert!(t.text().contains("web [def456] is idle"));

    // Refused: nothing reaches the model.
    t.typ("/peers refuse")
        .key(KeyCode::Enter, KeyModifiers::NONE);
    push(
        &mut t,
        serde_json::json!({ "type": "peer", "from": "api [abc123]", "text": "still there?" }),
    );
    push(
        &mut t,
        serde_json::json!({ "type": "peer_idle", "from": "web [def456]" }),
    );
    assert!(t.controls.try_recv().is_err());
    assert!(
        t.text()
            .contains("messages from other sessions aren't taken")
    );
}

#[cfg(unix)]
#[test]
fn peers_lists_this_session_and_the_others() {
    use lumo_core::peers::{Entry, Place, write};
    let dir = tempfile::tempdir().unwrap();
    let mut t = Term::new(100, 24);
    t.app.peers = crate::peers::Peers::new(Some(Place {
        dir: dir.path().into(),
        me: dir.path().join("ui-1.sock"),
    }));
    let peer = dir.path().join("ui-2.sock");
    let _listening = std::os::unix::net::UnixListener::bind(&peer).unwrap();
    write(&Entry::new(
        "abc123ff",
        Some("api"),
        std::path::Path::new("/src/api"),
        &peer,
        true,
    ))
    .unwrap();
    t.event(Event::Idle);
    t.typ("/peers").key(KeyCode::Enter, KeyModifiers::NONE);
    let screen = t.text();
    assert!(screen.contains("This session: demo ["), "{screen}");
    assert!(screen.contains("Other Lumo Code sessions (1):"), "{screen}");
    assert!(
        screen.contains("[busy]  ·  api [abc123]  ·  /src/api  ·  started 0s ago"),
        "{screen}"
    );
    assert!(
        screen.contains("Messages: go to the model, but wait for you in yolo mode"),
        "{screen}"
    );
}

#[test]
fn in_full_screen_the_prompt_can_be_selected_and_copied() {
    // A drag over the prompt selects what was typed, and letting go copies it as typed: the
    // line break kept, without the `›` marker or the continuation indent. A click puts the
    // cursor there.
    use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
    let (w, h) = (80, 20);
    let mut t = Term::new(w, h);
    t.app.fullscreen = true;
    let mut view = crate::fullscreen::View::default();
    let screen = |t: &mut Term, view: &mut crate::fullscreen::View| {
        let (rows, _) = view.frame(t.app.live(w as usize, h as usize), w as usize, h as usize);
        rows
    };
    let mouse = |t: &mut Term, view: &mut crate::fullscreen::View, kind, col: u16, row: usize| {
        let mut copied = view.on_mouse(MouseEvent {
            kind,
            column: col,
            row: row as u16,
            modifiers: KeyModifiers::NONE,
        });
        if let Some((kind, row, col)) = view.take_prompt_mouse() {
            copied = t.app.prompt_mouse(kind, row, col);
        }
        copied
    };
    let left = MouseButton::Left;
    t.typ("first line");
    t.key(KeyCode::Enter, KeyModifiers::SHIFT);
    t.typ("second line");
    let rows = screen(&mut t, &mut view);
    let at = rows
        .iter()
        .position(|r| r.to_string().starts_with("› first line"))
        .unwrap();
    assert!(rows[at + 1].to_string().starts_with("  second line"));

    // From `l` of "line" to the space after "second", on the next row.
    assert_eq!(
        mouse(&mut t, &mut view, MouseEventKind::Down(left), 8, at),
        None
    );
    assert_eq!(
        mouse(&mut t, &mut view, MouseEventKind::Drag(left), 4, at + 1),
        None
    );
    let copied = mouse(&mut t, &mut view, MouseEventKind::Up(left), 8, at + 1);
    assert_eq!(copied.as_deref(), Some("line\nsecond"));
    let reversed = |rows: &[ratatui::text::Line<'static>]| -> String {
        (rows.iter().flat_map(|r| r.spans.iter()))
            .filter(|s| {
                s.style
                    .add_modifier
                    .contains(ratatui::style::Modifier::REVERSED)
            })
            .map(|s| s.content.to_string())
            .collect()
    };
    let rows = screen(&mut t, &mut view);
    assert_eq!(
        reversed(&rows),
        "linesecond",
        "the selection stays highlighted"
    );

    // A key ends the selection; a click moves the cursor to where it lands.
    t.key(KeyCode::End, KeyModifiers::NONE);
    let rows = screen(&mut t, &mut view);
    assert_eq!(reversed(&rows), "");
    assert_eq!(
        mouse(&mut t, &mut view, MouseEventKind::Down(left), 2, at),
        None
    );
    assert_eq!(
        mouse(&mut t, &mut view, MouseEventKind::Up(left), 2, at),
        None
    );
    t.typ(">");
    assert_eq!(t.app.editor_text(), ">first line\nsecond line");
}

#[test]
fn backspace_or_delete_takes_out_the_selected_prompt_text() {
    use crossterm::event::{MouseButton, MouseEventKind};
    let left = MouseButton::Left;
    // Cols 2 and 7 are `h` and the space after "hello", past the `› ` marker; either direction.
    for (from, to, code) in [(2, 7, KeyCode::Backspace), (7, 2, KeyCode::Delete)] {
        let mut t = Term::new(80, 20);
        t.typ("hello world");
        t.app.prompt_mouse(MouseEventKind::Down(left), 0, from);
        t.app.prompt_mouse(MouseEventKind::Up(left), 0, to);
        t.key(code, KeyModifiers::NONE);
        t.typ(">");
        assert_eq!(t.app.editor_text(), "> world", "{code:?}");
    }
}

#[test]
fn deleting_a_selection_in_a_recalled_entry_keeps_the_draft() {
    use crossterm::event::{MouseButton, MouseEventKind};
    let left = MouseButton::Left;
    let mut t = Term::new(80, 20);
    t.typ("older entry").key(KeyCode::Enter, KeyModifiers::NONE);
    t.typ("my long draft").key(KeyCode::Up, KeyModifiers::NONE);
    // Cols 2 to 8 are "older " past the `› ` marker.
    t.app.prompt_mouse(MouseEventKind::Down(left), 0, 2);
    t.app.prompt_mouse(MouseEventKind::Up(left), 0, 8);
    t.key(KeyCode::Backspace, KeyModifiers::NONE);
    assert_eq!(t.app.editor_text(), "entry");
    t.key(KeyCode::Down, KeyModifiers::NONE);
    assert_eq!(t.app.editor_text(), "my long draft");
}

#[test]
fn a_command_shows_its_first_two_lines_and_160_characters() {
    // The command wraps rather than being cut to a row, up to 2 lines and
    // 160 characters, then `…`, while it runs and once it's done.
    let mut t = Term::new(80, 30);
    let long = "cargo test --workspace -- --skip pages_is_the_default_and_a_ref --nocapture";
    t.event(Event::ToolStarted {
        call: call("c1", "bash__run", long, Effect::Execute),
        auto: true,
    });
    let script: Vec<String> = (1..=12).map(|i| format!("echo step {i}")).collect();
    t.event(Event::ToolStarted {
        call: call("c2", "bash__run", &script.join("\n"), Effect::Execute),
        auto: true,
    });
    let very = format!("printf '{}' && echo end", "x".repeat(200));
    t.event(Event::ToolStarted {
        call: call("c3", "bash__run", &very, Effect::Execute),
        auto: true,
    });
    let text = t.text();
    assert!(text.contains("Bash cargo test --workspace"), "{text}");
    assert!(text.contains("--nocapture  0s"), "{text}");
    assert!(text.contains("Bash echo step 1  0s"), "{text}");
    assert!(text.contains("    echo step 2…"), "{text}");
    assert!(!text.contains("echo step 3"), "{text}");
    let at = text.find("printf '").unwrap() + "printf '".len();
    let shown = &text[at..at + text[at..].find('…').unwrap()];
    assert_eq!(shown.matches('x').count(), 160 - "printf '".len(), "{text}");
    assert!(!text.contains("echo end"), "{text}");

    // Done or denied, it shows the same: a failed call's card (with details on, so it shows on
    // its own) and a denied call's line.
    let mut t = Term::new(80, 30);
    t.typ("/details on");
    t.key(KeyCode::Enter, KeyModifiers::NONE);
    for e in ran("c2", "bash__run", &script.join("\n"), true) {
        t.event(e);
    }
    t.event(Event::ToolDenied {
        call: call("c4", "bash__run", &script.join("\n"), Effect::Execute),
        reason: "denied by user".into(),
    });
    let text = t.text();
    assert!(
        text.contains("✗ Bash echo step 1  exit 1\n    echo step 2…"),
        "{text}"
    );
    assert!(
        text.contains("⊘ Bash echo step 1  denied by user\n    echo step 2…"),
        "{text}"
    );
    // The transcript has it whole.
    t.key(KeyCode::Char('o'), KeyModifiers::CONTROL);
    let (rows, _) = t.app.overlay_view(80, 30).unwrap();
    let shown: String = rows.iter().map(|l| format!("{l}\n")).collect();
    assert!(shown.contains("    echo step 12"), "{shown}");
}

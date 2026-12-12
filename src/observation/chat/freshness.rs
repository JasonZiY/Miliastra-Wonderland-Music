//! 命令新老判定：把每帧无状态气泡序列对齐到上一帧，只有底部追加区才是新命令。
//!
//! 与 CommandLock 的区别：锁按“文本 + 绝对 y”记忆，无法区分“同一气泡滚动”与
//! “新命令落在同一槽位”；本模块用整屏有序序列的**对角对齐**判定“相对上一帧新追加
//! 在底部的是哪些”。
//!
//! 逐条对齐要求每一条旧气泡都认得出来，OCR 把其中一条读歪就会失败。失败后先按屏幕
//! 位置对齐，再不行就拿最近看过的气泡比对；都说不清的才保守判旧。

use std::collections::{HashMap, VecDeque};

use crate::observation::chat::RecognizedChatMessage;
use crate::text::{OCR_TRAILING_NOISE, normalize_chat_text};

/// 锚点最少长度：低于此值认为对齐不成立，保守判旧。
const MIN_ANCHOR: usize = 1;
const POS_TOL: i32 = 8;
const EDIT_LIMIT: usize = 4;
const EDIT_MAX_CHARS: usize = 96;
/// 记住最近看过的多少条气泡。一屏最多五六条，这里约合最近七八屏。
const RECENT_LIMIT: usize = 40;
/// 至少这么长的气泡再次出现，才能证明它上方的内容更旧；「@确认」「哈哈」会反复发。
const ORDER_EVIDENCE_CHARS: usize = 4;
/// 按位置对齐时，一条认得准的旧气泡值多少分；像但不确定的值 1 分。
const SAME_SCORE: i32 = 2;

/// 基线的种类，决定首屏命令如何处理。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BaselineKind {
    /// 进程启动/重启（含改配置重启）：首屏命令全部无视。
    AppStart,
    /// 进入大厅/世界（有过场加载）：首屏粉色无视、蓝色交付。
    HallWorldSwitch,
    /// 临时切界面后返回：全部无视（场景 3）。
    PanelReturn,
}

impl BaselineKind {
    /// 由现有 reset_chat_observation_baseline(reason) 的原因串映射；未知原因保守按返回处理。
    pub(crate) fn from_reason(reason: &str) -> Self {
        if reason.contains("千星") || reason.contains("大厅") {
            Self::HallWorldSwitch
        } else {
            Self::PanelReturn
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewPhase {
    Idle,
    Baseline,
    Streaming,
    Discontinuity,
}

impl Default for ViewPhase {
    fn default() -> Self {
        ViewPhase::Idle
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Freshness {
    New,
    Seen,
    Unknown,
}

/// 无状态每帧输入。
pub(crate) struct FreshFrame<'a> {
    pub(crate) trusted: bool,
    /// 仅在该帧是某个基线事件的第一帧时给出。
    pub(crate) baseline: Option<BaselineKind>,
    /// 画面只会在底部追加、不会被人往上翻（一级大厅浮窗）。
    /// 能翻页的聊天对不上时，没见过的气泡可能是更早的历史，不能当成新消息。
    pub(crate) append_only: bool,
    /// 按 block.y 升序的全部气泡（含非命令气泡，它们是锚点）。
    pub(crate) bubbles: &'a [RecognizedChatMessage],
}

pub(crate) struct FrameDecision {
    pub(crate) freshness: Vec<Freshness>,
    /// 每个气泡匹配到的上一帧索引；None 表示尾部新增。
    pub(crate) matched: Vec<Option<usize>>,
    pub(crate) phase: ViewPhase,
    pub(crate) scroll_delta: Option<i32>,
}

#[derive(Clone)]
struct Snapshot {
    y: i32,
    message_type: String,
    sender: Option<String>,
    text: String,
}

impl Snapshot {
    fn of(bubble: &RecognizedChatMessage) -> Self {
        Self {
            y: bubble.block.y,
            message_type: bubble.message_type.clone(),
            sender: bubble.sender.clone(),
            text: bubble.text.clone(),
        }
    }

    fn key(&self) -> String {
        format!(
            "{}\u{1}{}\u{1}{}",
            normalize_chat_text(self.sender.as_deref().unwrap_or("")),
            normalize_chat_text(&self.text),
            self.message_type
        )
    }
}

/// 每个聊天一份的新鲜度状态：跨 Tracker 重建存活（放在 State 层）。
#[derive(Default)]
pub(crate) struct SequenceFreshness {
    phase: ViewPhase,
    initialized: bool,
    /// 上一次观测到聊天不可见；下一帧作不连续处理（保守）。
    pending_discontinuity: bool,
    /// 聊天框曾不在画面上：重开后的第一帧内容由 `decide_reopened_screen` 判新旧。
    cold_absent: bool,
    prev: Vec<Snapshot>,
    /// 最近看过的气泡，旧的在前：对不上前一屏时，用它拦住已经看过的旧命令。
    recent: VecDeque<Snapshot>,
}

/// 聊天区不可见的性质。
///
/// 两者对"下一帧怎么判新"的要求相反，不能合并处理：
/// 短暂过渡时旧气泡仍在屏上，靠对齐判追加最准；
/// 长时间消失后旧气泡可能还在、也可能已全部滚走，重开第一帧要先找重叠再判新。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewAbsence {
    /// 短暂过渡（面板切换、搜索展开）：`prev` 仍可能有效，保留交叠对齐。
    Transient,
    /// 聊天区真的消失过（闲置超时收起、切界面、加载）：`prev` 只用来认出重开后
    /// 仍在屏上的旧气泡，认不出时整屏按新消息处理。
    Long,
}

impl SequenceFreshness {
    /// 聊天不可见（publish_no_chat）：不推进对齐，下一帧按不连续处理。
    pub(crate) fn mark_view_disappeared(&mut self) {
        self.pending_discontinuity = true;
    }

    /// 聊天区不存在或首屏为空：等价于“首屏没有命令”。
    ///
    /// 首屏抑制的唯一目的是不让 BOT 刚启动就读到**旧命令**；既然这一屏根本没有命令，
    /// 冷基线就此消费，之后出现的命令都按新命令处理（不再强制 AppStart 全旧）。
    ///
    /// 已有 `prev`（此前见过聊天）时默认不改动，保留交叠对齐能力——这适用于
    /// 面板过渡、搜索框展开等短暂过渡：旧气泡仍在屏幕上，对齐能正确判出追加区。
    ///
    /// "聊天区真的消失过"（闲置超时收起、切界面、加载）传 `ViewAbsence::Long`：
    /// 常规对齐失败会整帧判旧，好友私聊的第一条命令就是这样被吞掉的，所以重开首帧
    /// 走 `decide_reopened_screen`。`prev` 必须保留：清空它就分不出哪些气泡消失前
    /// 已经看过，屏上的旧命令会被整批重新执行。
    pub(crate) fn mark_view_absent(&mut self, absence: ViewAbsence) {
        match absence {
            ViewAbsence::Long => {
                self.initialized = true;
                self.cold_absent = true;
            }
            ViewAbsence::Transient => {
                if !self.initialized {
                    self.initialized = true;
                    self.cold_absent = true;
                    self.prev.clear();
                }
            }
        }
    }

    pub(crate) fn observe(&mut self, frame: &FreshFrame<'_>) -> FrameDecision {
        let decision = self.decide(frame);
        if frame.trusted {
            self.remember(frame.bubbles);
        }
        decision
    }

    fn remember(&mut self, bubbles: &[RecognizedChatMessage]) {
        for bubble in bubbles {
            let snapshot = Snapshot::of(bubble);
            if normalize_chat_text(&snapshot.text).is_empty() {
                continue;
            }
            self.recent
                .retain(|seen| likeness(seen, &snapshot) != Likeness::Same);
            self.recent.push_back(snapshot);
        }
        let excess = self.recent.len().saturating_sub(RECENT_LIMIT);
        self.recent.drain(..excess);
    }

    fn decide(&mut self, frame: &FreshFrame<'_>) -> FrameDecision {
        let len = frame.bubbles.len();
        let all = |phase: ViewPhase, freshness: Freshness| FrameDecision {
            freshness: vec![freshness; len],
            matched: vec![None; len],
            phase,
            scroll_delta: None,
        };

        // 0) 聊天框刚重新出现：与消失前的最后一屏比对，只交付其后追加的大厅消息；
        //    过期的基线事件不得作用于这一帧。
        //
        //    但可信性判定必须最先执行：不可信帧不构成“内容真的出现了”的证据，
        //    不得推进冷基线（也不得清 cold_absent / pending_discontinuity），
        //    否则一次坏 OCR 就能把首屏历史洗成新命令。
        if self.cold_absent && len > 0 {
            if !frame.trusted {
                self.phase = ViewPhase::Discontinuity;
                return all(ViewPhase::Discontinuity, Freshness::Unknown);
            }
            self.cold_absent = false;
            self.phase = ViewPhase::Streaming;
            let freshness = decide_reopened_screen(&self.prev, frame.bubbles);
            self.prev = frame.bubbles.iter().map(Snapshot::of).collect();
            self.initialized = true;
            // “可信后首次确认”才清不连续标记，与下面的常规分支保持一致。
            self.pending_discontinuity = false;
            return FrameDecision {
                freshness,
                matched: vec![None; len],
                phase: ViewPhase::Streaming,
                scroll_delta: None,
            };
        }

        // 1) 基线事件：本帧按种类处理，并重建对齐基准。
        if let Some(kind) = frame.baseline {
            // 该 chat 的第一个基线（进程启动/重启后首见）一律全旧；
            // 之后的基线才按原因区分为“进入大厅/世界”与“切界面返回”。
            let kind = if self.initialized {
                kind
            } else {
                BaselineKind::AppStart
            };
            let phase = if kind == BaselineKind::AppStart {
                ViewPhase::Baseline
            } else {
                ViewPhase::Streaming
            };
            let mut decision = all(phase, Freshness::Unknown);
            if kind == BaselineKind::HallWorldSwitch {
                // 命令来源只有 blue（大厅）与 pink（好友）；金色/黄色 marker 仅用于 OCR 分块，不在此列。
                for (slot, bubble) in decision.freshness.iter_mut().zip(frame.bubbles) {
                    if bubble.message_type == "blue" {
                        *slot = Freshness::New;
                    }
                }
            }
            self.phase = phase;
            self.prev = frame.bubbles.iter().map(Snapshot::of).collect();
            self.initialized = true;
            self.pending_discontinuity = false;
            return decision;
        }

        // 2) 空帧：不构成追加证据。
        if len == 0 {
            let phase = if self.initialized {
                ViewPhase::Streaming
            } else {
                ViewPhase::Baseline
            };
            self.phase = phase;
            return all(phase, Freshness::Unknown);
        }
        // 3) 不可信帧 / 不连续：保守判旧并重建基准。
        if !frame.trusted || !self.initialized || self.pending_discontinuity {
            self.phase = ViewPhase::Discontinuity;
            self.prev = frame.bubbles.iter().map(Snapshot::of).collect();
            self.initialized = true;
            self.pending_discontinuity = false;
            return all(ViewPhase::Discontinuity, Freshness::Unknown);
        }

        // 4) 对角对齐：锚点必须以 cur[0] 起、止于 prev[n-1]、零跳过、长度 >= MIN_ANCHOR。
        let n = self.prev.len();
        let m = len;
        let mut best: Option<(usize, i32)> = None;
        for k in (MIN_ANCHOR..=n.min(m)).rev() {
            let base = n - k;
            let delta = frame.bubbles[0].block.y - self.prev[base].y;
            if (0..k).all(|i| bubble_matches(&self.prev[base + i], &frame.bubbles[i], delta)) {
                best = Some((k, delta));
                break;
            }
        }
        // 吻合的条数不多时可能只是碰巧：有人重复发同一句闲聊，上一屏末尾就会对上这一屏
        // 开头，把整屏旧命令判新。按位置对齐的证据更多时以它为准。
        let by_position = align_by_position(&self.prev, frame.bubbles)
            .filter(|(score, _)| best.is_none_or(|(k, _)| *score > SAME_SCORE * k as i32));
        let Some((k, delta)) = best.filter(|_| by_position.is_none()) else {
            let decision = by_position
                .map(|(_, decision)| decision)
                .unwrap_or_else(|| {
                    let mut decision = all(ViewPhase::Discontinuity, Freshness::Unknown);
                    if frame.append_only {
                        decision.freshness = unseen_at_bottom(&self.recent, frame.bubbles);
                    }
                    decision
                });
            self.phase = decision.phase;
            self.prev = frame.bubbles.iter().map(Snapshot::of).collect();
            return decision;
        };

        let mut decision = FrameDecision {
            freshness: vec![Freshness::Seen; m],
            matched: vec![None; m],
            phase: ViewPhase::Streaming,
            scroll_delta: Some(delta),
        };
        for i in 0..k {
            decision.matched[i] = Some(n - k + i);
        }
        // 尾部 = 底部追加区，默认全部为新；C1'：同键只认最靠下那条。
        mark_bottom_most_command_new(&frame.bubbles[k..], &mut decision.freshness[k..]);

        self.phase = ViewPhase::Streaming;
        self.prev = frame.bubbles.iter().map(Snapshot::of).collect();
        decision
    }
}

/// 按屏幕位置对齐：整段聊天是刚性滚动的，认得出的旧气泡给出位移，
/// 其余旧气泡该在哪里也就定了。位置对得上的旧气泡即使被读错也沿用原来的编号，
/// 只有上一屏最后一条下方的气泡算新。
///
/// 必须有认得准的气泡作锚，并且对得上的多于对不上的：一屏乱码之后恢复正常时，
/// 不能凭一条碰巧相同的气泡把整屏旧命令判新。返回得分与判定。
fn align_by_position(
    prev: &[Snapshot],
    bubbles: &[RecognizedChatMessage],
) -> Option<(i32, FrameDecision)> {
    let current: Vec<Snapshot> = bubbles.iter().map(Snapshot::of).collect();
    let (top, bottom) = (current.first()?.y, current.last()?.y);
    let last = prev.last()?.y;
    let mut best: Option<(i32, usize, i32, Vec<Option<usize>>)> = None;
    for (anchor, bubble) in prev
        .iter()
        .flat_map(|old| current.iter().map(move |new| (old, new)))
        .filter(|(old, new)| likeness(old, new) == Likeness::Same)
    {
        let delta = bubble.y - anchor.y;
        let mut matched = vec![None; current.len()];
        let mut score = 0;
        for (index, old) in prev.iter().enumerate() {
            let expected = old.y + delta;
            match current
                .iter()
                .position(|new| (new.y - expected).abs() <= POS_TOL)
            {
                Some(at) => match likeness(old, &current[at]) {
                    Likeness::Same => {
                        score += SAME_SCORE;
                        matched[at] = Some(index);
                    }
                    Likeness::Close => {
                        score += 1;
                        matched[at] = Some(index);
                    }
                    Likeness::Different => score -= SAME_SCORE,
                },
                // 已滚出顶部，或这一屏还没显示到它，都不说明对错。
                None if expected < top || expected > bottom => {}
                None => score -= 1,
            }
        }
        let seen_end = current
            .iter()
            .position(|new| new.y > last + delta + POS_TOL)
            .unwrap_or(current.len());
        // 并列时取看过部分较短的，与 `overlap_end` 同一口径。
        let better = best
            .as_ref()
            .is_none_or(|(top, end, ..)| (score, *end) > (*top, seen_end));
        if score > 0 && better {
            best = Some((score, seen_end, delta, matched));
        }
    }
    let (score, seen_end, delta, matched) = best?;
    let mut freshness = vec![Freshness::Seen; bubbles.len()];
    mark_bottom_most_command_new(&bubbles[seen_end..], &mut freshness[seen_end..]);
    // 该在屏上却没在原位的旧气泡，若在下方原样出现，多半是气泡还在滑入，不是又发了一遍。
    for (index, new) in current.iter().enumerate().skip(seen_end) {
        let moved = prev.iter().enumerate().any(|(at, old)| {
            old.y + delta >= top
                && !matched.contains(&Some(at))
                && likeness(old, new) == Likeness::Same
        });
        if moved {
            freshness[index] = Freshness::Seen;
        }
    }
    let decision = FrameDecision {
        freshness,
        matched,
        phase: ViewPhase::Streaming,
        scroll_delta: Some(delta),
    };
    Some((score, decision))
}

/// 完全对不上前一屏时（两次扫描之间消息太多，旧的全被顶走）：最近没看过的算新。
///
/// 画面只在底部追加，所以看过的气泡上方都更旧，即使没认出来也不算新。
fn unseen_at_bottom(
    recent: &VecDeque<Snapshot>,
    bubbles: &[RecognizedChatMessage],
) -> Vec<Freshness> {
    let seen: Vec<bool> = bubbles
        .iter()
        .map(|bubble| {
            let snapshot = Snapshot::of(bubble);
            recent
                .iter()
                .any(|old| likeness(old, &snapshot) != Likeness::Different)
        })
        .collect();
    let length = |bubble: &RecognizedChatMessage| normalize_chat_text(&bubble.text).chars().count();
    let start = (0..bubbles.len())
        .rev()
        .find(|&index| seen[index] && length(&bubbles[index]) >= ORDER_EVIDENCE_CHARS)
        .map_or(0, |index| index + 1);
    let mut freshness = vec![Freshness::Unknown; bubbles.len()];
    mark_bottom_most_command_new(&bubbles[start..], &mut freshness[start..]);
    for (index, slot) in freshness.iter_mut().enumerate() {
        if seen[index] || length(&bubbles[index]) == 0 {
            *slot = Freshness::Unknown;
        }
    }
    freshness
}

/// 聊天框重新出现后的第一屏：哪些是新消息。
///
/// - 与消失前的最后一屏有重叠：重叠及其上方的大厅消息都看过，只有下方追加的算新；
/// - 有旧画面但毫无重叠：旧消息已全部滚走，整屏都是新的；
/// - 从没见过这个聊天（进程刚启动）：无从比对，只认把聊天框顶出来的最后一条大厅消息，
///   否则重启前执行过的命令会整批重跑。
///
/// 只约束大厅（blue）。好友面板重开时常只渲染最新一条，文本相同也可能是新发的，
/// 按“看过”处理会吞掉命令，因此粉色维持“同键最靠下的算新”。
fn decide_reopened_screen(prev: &[Snapshot], bubbles: &[RecognizedChatMessage]) -> Vec<Freshness> {
    let mut freshness = vec![Freshness::Seen; bubbles.len()];
    mark_bottom_most_command_new(bubbles, &mut freshness);
    let seen_end = if prev.is_empty() {
        bubbles
            .iter()
            .rposition(|bubble| bubble.message_type == "blue")
            .unwrap_or(0)
    } else {
        overlap_end(prev, bubbles).unwrap_or(0)
    };
    for (slot, bubble) in freshness.iter_mut().zip(bubbles).take(seen_end) {
        if bubble.message_type == "blue" {
            *slot = Freshness::Seen;
        }
    }
    freshness
}

/// 上一屏的末尾落在当前屏的哪里：返回“看过的部分”在当前屏中的长度，无重叠为 None。
///
/// 两屏是同一条消息流的两个窗口，逐个尝试整体位移，取吻合最多的一个。重叠区里吻合的
/// 必须多于不吻合的：个别气泡会被 OCR 读错，不能因此把整屏旧命令判新。并列时取看过
/// 部分较短的，避免吞掉与上一条同文的新命令。重开后布局可能整体变化，不比较 y。
///
/// 当前屏也可能停在上一屏末尾之前（淡入只画出一部分、被往上翻过），此时整屏都看过；
/// 但至少要吻合两条才算数：只剩一条时，它更可能是重发的同文命令。
fn overlap_end(prev: &[Snapshot], bubbles: &[RecognizedChatMessage]) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    // `end` 是上一屏最后一条在当前屏中的下标 + 1，超出当前屏表示它还没有显示出来。
    for end in 1..bubbles.len() + prev.len() {
        let hidden = end.saturating_sub(bubbles.len());
        let overlap = end.min(prev.len()) - hidden;
        let matches = (hidden + 1..=hidden + overlap)
            .filter(|back| same_bubble(&prev[prev.len() - back], &bubbles[end - back]))
            .count();
        let enough = matches * 2 > overlap && (hidden == 0 || matches >= 2);
        if enough && best.is_none_or(|(most, _)| matches > most) {
            best = Some((matches, end.min(bubbles.len())));
        }
    }
    best.map(|(_, end)| end)
}

/// 把“底部追加区”的判定应用到一段气泡：命令候选只有同键最靠下的那条算新。
/// C1'：OCR 常把同一条命令读成多行/多块，只认最靠下的。
fn mark_bottom_most_command_new(bubbles: &[RecognizedChatMessage], freshness: &mut [Freshness]) {
    let mut last_by_key: HashMap<String, usize> = HashMap::new();
    for (i, bubble) in bubbles.iter().enumerate() {
        let snapshot = Snapshot::of(bubble);
        if is_command_candidate(&snapshot.text) {
            last_by_key.insert(snapshot.key(), i);
        }
    }
    for (i, bubble) in bubbles.iter().enumerate() {
        let snapshot = Snapshot::of(bubble);
        let candidate = is_command_candidate(&snapshot.text);
        let bottom_most = last_by_key.get(&snapshot.key()) == Some(&i);
        freshness[i] = if !candidate || bottom_most {
            Freshness::New
        } else {
            Freshness::Seen
        };
    }
}

fn bubble_matches(prev: &Snapshot, cur: &RecognizedChatMessage, delta: i32) -> bool {
    (cur.block.y - prev.y - delta).abs() <= POS_TOL && same_bubble(prev, cur)
}

/// 不看位置，只按颜色、发送者与文本判断是否同一条气泡。
fn same_bubble(prev: &Snapshot, cur: &RecognizedChatMessage) -> bool {
    if prev.message_type != cur.message_type {
        return false;
    }
    if let (Some(a), Some(b)) = (prev.sender.as_deref(), cur.sender.as_deref()) {
        if !a.is_empty() && !b.is_empty() && normalize_chat_text(a) != normalize_chat_text(b) {
            return false;
        }
    }
    // 命令候选必须精确匹配：命令短、分支多，允许编辑距离会把 &M3 与 &M4 误并成同一气泡。
    // 只有非命令（闲聊/回复）才允许有界编辑距离的近似匹配。
    if is_command_candidate(&prev.text) || is_command_candidate(&cur.text) {
        command_text_equal(&prev.text, &cur.text)
    } else {
        text_similar(&prev.text, &cur.text)
    }
}

/// 两次识别有多像同一条气泡。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Likeness {
    /// 认得准，可以单独作为对齐的锚。
    Same,
    /// 像是同一条被读歪了或只露出一部分；只能佐证，不能作锚。
    Close,
    Different,
}

/// 比 `same_bubble` 宽：容许署名读歪，也容许开头的 `@` 被读成别的符号或漏掉。
fn likeness(old: &Snapshot, new: &Snapshot) -> Likeness {
    if old.message_type != new.message_type
        || !sender_similar(old.sender.as_deref(), new.sender.as_deref())
    {
        return Likeness::Different;
    }
    let a = normalize_chat_text(&old.text);
    let b = normalize_chat_text(&new.text);
    if a.is_empty() || b.is_empty() {
        return Likeness::Different;
    }
    let same = match (is_command_candidate(&a), is_command_candidate(&b)) {
        (true, true) => command_text_equal(&a, &b),
        (false, false) => text_similar(&a, &b),
        (true, false) => equal_without_prefix(&a, &b),
        (false, true) => equal_without_prefix(&b, &a),
    };
    if same {
        return Likeness::Same;
    }
    let shorter = a.chars().count().min(b.chars().count());
    // 命令短，容差更严：`@下一首` 与 `@上一首` 只差一个字，不是同一条。
    let allowed = EDIT_LIMIT.min((shorter - 1) / 4);
    if (shorter >= 2 && (a.contains(&b) || b.contains(&a)))
        || (allowed > 0 && bounded_levenshtein(&a, &b, allowed))
    {
        Likeness::Close
    } else {
        Likeness::Different
    }
}

/// `command` 去掉开头的符号后，是否就是 `other`（它可能整个漏掉符号，也可能读成别的字符）。
fn equal_without_prefix(command: &str, other: &str) -> bool {
    let without_first = |text: &str| text.chars().skip(1).collect::<String>();
    let body = without_first(command);
    body.chars().count() >= 2 && (body == other || body == without_first(other))
}

/// 署名是否可能是同一个人：缺失、多读或漏读边缘字符、长名字错一两个字都算。
fn sender_similar(left: Option<&str>, right: Option<&str>) -> bool {
    let a = normalize_chat_text(left.unwrap_or(""));
    let b = normalize_chat_text(right.unwrap_or(""));
    if a.is_empty() || b.is_empty() || a == b {
        return true;
    }
    let shorter = a.chars().count().min(b.chars().count());
    a.contains(&b)
        || b.contains(&a)
        || (shorter >= 3 && bounded_levenshtein(&a, &b, EDIT_LIMIT.min(shorter / 3)))
}

/// 命令候选的精确匹配：归一化（折全角、去空白）后去掉尾部 OCR 噪声，必须完全相等。
fn command_text_equal(left: &str, right: &str) -> bool {
    let a = normalize_chat_text(left);
    let b = normalize_chat_text(right);
    a.trim_end_matches(OCR_TRAILING_NOISE) == b.trim_end_matches(OCR_TRAILING_NOISE)
}

/// 文本是否可能是同一条气泡的两次识别（相等 / 尾部噪声 / 截断 / 有界编辑距离）。
fn text_similar(left: &str, right: &str) -> bool {
    let a = normalize_chat_text(left);
    let b = normalize_chat_text(right);
    // 空串只与空串相似：一侧空、一侧非空是两条不同的气泡。
    // 旧实现两侧任一为空都返回 true，任何归一化后为空的文本都能锚定到任意非空气泡。
    if a.is_empty() || b.is_empty() {
        return a.is_empty() && b.is_empty();
    }
    if a == b {
        return true;
    }
    let ta = a.trim_end_matches(OCR_TRAILING_NOISE);
    let tb = b.trim_end_matches(OCR_TRAILING_NOISE);
    if ta == tb || ta.starts_with(tb) || tb.starts_with(ta) {
        return true;
    }
    // 编辑距离上限按较短文本长度缩放：短文本必须几乎完全一致，否则 `A` 与 `B`
    // 会因距离 1 被当成同一气泡，锚点会把新增行一并吞入。
    let allowed = EDIT_LIMIT.min(ta.chars().count().min(tb.chars().count()) / 3);
    allowed > 0 && bounded_levenshtein(&ta, &tb, allowed)
}

fn bounded_levenshtein(a: &str, b: &str, limit: usize) -> bool {
    let a: Vec<char> = a.chars().take(EDIT_MAX_CHARS).collect();
    let b: Vec<char> = b.chars().take(EDIT_MAX_CHARS).collect();
    if a.len().abs_diff(b.len()) > limit {
        return false;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        let mut row_min = cur[0];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
            row_min = row_min.min(cur[j + 1]);
        }
        if row_min > limit {
            return false;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()] <= limit
}

/// 首字符是否为 @/#（全角亦可）。
fn is_command_candidate(text: &str) -> bool {
    matches!(
        text.trim_start().chars().next(),
        Some('@' | '＠' | '#' | '＃' | '&' | '＆')
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    fn bubble(y: i32, text: &str) -> RecognizedChatMessage {
        RecognizedChatMessage {
            text: text.to_string(),
            sender: Some("2#BOT|勿加".to_string()),
            raw_sender: None,
            message_type: "blue".to_string(),
            block: Rect::new(0, y, 400, 28),
            sender_in_friend_list: false,
        }
    }

    fn rows(items: &[(&str, i32)]) -> Vec<RecognizedChatMessage> {
        items.iter().map(|(text, y)| bubble(*y, text)).collect()
    }

    fn observe(
        state: &mut SequenceFreshness,
        baseline: Option<BaselineKind>,
        items: &[(&str, i32)],
    ) -> FrameDecision {
        let bubbles = rows(items);
        state.observe(&FreshFrame {
            trusted: true,
            baseline,
            append_only: false,
            bubbles: &bubbles,
        })
    }

    fn new_of(decision: &FrameDecision, index: usize) -> Freshness {
        decision.freshness[index]
    }

    #[test]
    fn app_start_ignores_first_screen() {
        let mut state = SequenceFreshness::default();
        let d = observe(
            &mut state,
            Some(BaselineKind::AppStart),
            &[("@状态", 100), ("闲聊", 130)],
        );
        assert!(d.freshness.iter().all(|f| *f == Freshness::Unknown));
    }

    #[test]
    fn hall_switch_delivers_blue_and_hides_pink() {
        let mut state = SequenceFreshness::default();
        // 该 chat 的第一个基线一律 AppStart（全旧），先把状态初始化。
        let seed = [bubble(10, "seed")];
        let _ = state.observe(&FreshFrame {
            trusted: true,
            baseline: Some(BaselineKind::AppStart),
            append_only: false,
            bubbles: &seed,
        });
        let bubbles = vec![
            {
                let mut b = bubble(100, "@状态");
                b.message_type = "pink".to_string();
                b
            },
            bubble(130, "@状态"),
        ];
        let d = state.observe(&FreshFrame {
            trusted: true,
            baseline: Some(BaselineKind::HallWorldSwitch),
            append_only: false,
            bubbles: &bubbles,
        });
        assert_eq!(d.freshness[0], Freshness::Unknown, "粉色首屏必须无视");
        assert_eq!(d.freshness[1], Freshness::New, "蓝色首屏照常交付");
    }

    #[test]
    fn appended_at_bottom_is_new() {
        let mut state = SequenceFreshness::default();
        let _ = observe(
            &mut state,
            Some(BaselineKind::HallWorldSwitch),
            &[("A", 100), ("B", 130), ("C", 160), ("D", 190), ("E", 220)],
        );
        // 整屏上滚 30px，底部新增 F。
        let d = observe(
            &mut state,
            None,
            &[("B", 70), ("C", 100), ("D", 130), ("E", 160), ("F", 190)],
        );
        assert_eq!(new_of(&d, 4), Freshness::New, "底部 F 应为新");
        assert!(d.freshness[..4].iter().all(|f| *f == Freshness::Seen));
    }

    #[test]
    fn same_frame_identical_only_bottom_is_new() {
        let mut state = SequenceFreshness::default();
        let _ = observe(
            &mut state,
            Some(BaselineKind::HallWorldSwitch),
            &[("A", 100), ("B", 130), ("C", 160)],
        );
        // 上一帧末两条 B/C 保留，尾部两条同文本 @CC。
        let d = observe(
            &mut state,
            None,
            &[("B", 130), ("C", 160), ("@CC", 190), ("@CC", 220)],
        );
        assert_eq!(new_of(&d, 2), Freshness::Seen, "同键上方那条必须判旧");
        assert_eq!(new_of(&d, 3), Freshness::New, "同键最靠下那条才是新");
    }

    #[test]
    fn panel_return_is_all_old() {
        let mut state = SequenceFreshness::default();
        let _ = observe(
            &mut state,
            Some(BaselineKind::HallWorldSwitch),
            &[("A", 100), ("B", 130)],
        );
        let d = observe(
            &mut state,
            Some(BaselineKind::PanelReturn),
            &[("@状态", 100), ("m1", 130)],
        );
        assert!(d.freshness.iter().all(|f| *f == Freshness::Unknown));
    }

    #[test]
    fn no_common_anchor_is_all_old() {
        let mut state = SequenceFreshness::default();
        let _ = observe(
            &mut state,
            Some(BaselineKind::HallWorldSwitch),
            &[("A", 100), ("B", 130), ("C", 160)],
        );
        // 两次观测之间追加超过窗口行数：无共同锚，保守判旧。
        let d = observe(&mut state, None, &[("X", 100), ("Y", 130), ("Z", 160)]);
        assert!(d.freshness.iter().all(|f| *f == Freshness::Unknown));
    }

    #[test]
    fn ocr_noise_revision_still_anchors() {
        let mut state = SequenceFreshness::default();
        let _ = observe(
            &mut state,
            Some(BaselineKind::HallWorldSwitch),
            &[("标点测试，", 100), ("B", 130), ("C", 160)],
        );
        let d = observe(
            &mut state,
            None,
            &[
                ("标点测试，。！？；：", 100),
                ("B", 130),
                ("C", 160),
                ("D", 190),
            ],
        );
        assert_eq!(new_of(&d, 3), Freshness::New);
        assert_eq!(new_of(&d, 0), Freshness::Seen);
    }

    #[test]
    fn empty_text_is_not_similar_to_non_empty() {
        assert!(text_similar("", ""), "两侧都空才是同一条空气泡");
        assert!(
            !text_similar("", "@命令"),
            "空文本不能锚定到非空命令（否则任何空气泡都能吞掉一条新命令）"
        );
        assert!(!text_similar("@命令", ""), "非空文本也不能锚定到空气泡");
        assert!(!text_similar("   ", "闲聊"), "归一化后为空同样不得相似");
    }

    #[test]
    fn untrusted_frame_does_not_advance_cold_absent_baseline() {
        let mut state = SequenceFreshness::default();
        state.mark_view_absent(ViewAbsence::Long);
        let untrusted = [bubble(10, "@历史")];
        let decision = state.observe(&FreshFrame {
            trusted: false,
            baseline: None,
            append_only: false,
            bubbles: &untrusted,
        });
        assert!(
            decision
                .freshness
                .iter()
                .all(|freshness| *freshness == Freshness::Unknown),
            "不可信帧必须全 Unknown: {:?}",
            decision.freshness
        );
        assert_eq!(decision.phase, ViewPhase::Discontinuity);

        // 冷基线没有被这次坏帧“兑现”：可信后的第一帧内容仍按“首屏无聊天”判新。
        let trusted = observe(&mut state, None, &[("@新", 10)]);
        assert_eq!(trusted.freshness[0], Freshness::New);
        assert_eq!(trusted.phase, ViewPhase::Streaming);
    }
}

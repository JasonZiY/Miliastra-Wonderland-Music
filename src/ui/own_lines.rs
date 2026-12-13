//! 机器人自己在大厅里说过的话。
//!
//! 一级聊天框不标明哪句是本机账号说的：机器人的发言和玩家的一样带着昵称出现，也一样会
//! 被读回来。AI 的回答常自称触发词，读回来就像有人在叫它，于是对着自己再答一遍。
//! 这里记住刚说过的话，让触发判定认得出自己。

use std::collections::VecDeque;

use crate::text::{edit_distance_within, normalize_comparison_text, sender_names_similar};

/// 记住最近多少句。一屏最多五六条，留出几屏的余量。
const REMEMBERED_LINES: usize = 24;
/// 比这更短的话谁都可能说，只认一字不差的。
const MIN_FUZZY_CHARS: usize = 6;

struct OwnLine {
    text: String,
    /// 第一次读回来时屏幕上显示的昵称。有人照抄这句话时，靠它分清是谁说的。
    shown_as: Option<String>,
}

#[derive(Default)]
pub(crate) struct OwnLines {
    lines: VecDeque<OwnLine>,
}

impl OwnLines {
    pub(crate) fn remember(&mut self, line: &str) {
        let text = normalize_comparison_text(line);
        if text.is_empty() {
            return;
        }
        // 同一句话只留一份，否则照抄它的玩家会对上还没读回来的那一份。
        let repeated = self.lines.iter().position(|line| line.text == text);
        let shown_as = repeated
            .and_then(|index| self.lines.remove(index))
            .and_then(|line| line.shown_as);
        if self.lines.len() >= REMEMBERED_LINES {
            self.lines.pop_front();
        }
        self.lines.push_back(OwnLine { text, shown_as });
    }

    /// `sender` 说的这句话，是不是机器人自己刚说过的那句。
    pub(crate) fn recognize(&mut self, sender: &str, text: &str) -> bool {
        let text = normalize_comparison_text(text);
        let own = self.lines.iter_mut().rev().find(|line| {
            same_line(&line.text, &text)
                && sender_names_similar(line.shown_as.as_deref(), Some(sender))
        });
        own.map(|line| line.shown_as.get_or_insert_with(|| sender.to_string()))
            .is_some()
    }
}

/// 说出去的一句和读回来的一句是否相同：容许读错几个字、只露出半条、与相邻一条粘在一起。
fn same_line(sent: &str, seen: &str) -> bool {
    if sent == seen {
        return true;
    }
    let (sent_len, seen_len) = (sent.chars().count(), seen.chars().count());
    let shorter = sent_len.min(seen_len);
    if shorter < MIN_FUZZY_CHARS {
        return false;
    }
    let partial =
        shorter * 2 >= sent_len.max(seen_len) && (sent.contains(seen) || seen.contains(sent));
    partial || edit_distance_within(sent, seen, shorter / 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(lines: &[&str]) -> OwnLines {
        let mut own = OwnLines::default();
        for line in lines {
            own.remember(line);
        }
        own
    }

    /// 2026-12-12 现场：奶蛙说完话，自己读回来又答了一遍，两次都是如此。
    #[test]
    fn its_own_reply_read_back_is_recognized() {
        let mut own = said(&[
            "*把脚蹼搭在肚子上打了个哈欠* 哎，来啦！奶蛙在这儿候着呢。",
            "这会儿想听歌还是陪我玩点啥？",
            "奶蛙的肚子借你靠，软的。",
        ]);
        assert!(own.recognize(
            "机器人",
            "*把脚蹼搭在肚子上打了个哈欠* 哎，来啦！奶蛙在这儿候着呢。"
        ));
        assert!(own.recognize("机器人", "奶蛙的肚子借你靠，软的。"));
        // 别人叫它照常触发。
        for question in ["奶蛙奶蛙", "奶蛙撒个娇", "奶蛙的肚子是软的吗"] {
            assert!(!own.recognize("玩家甲", question), "{question}");
        }
    }

    /// 读回来常有错字、漏标点、被游戏换成星号，或者只露出前半条。
    #[test]
    fn misread_or_partly_shown_replies_are_still_recognized() {
        let mut own = said(&[
            "*用脚蹼啪嗒啪嗒踩了两下地面* 哎，奶蛙在！哦齁齁，这回又要考我啥？",
            "*踮起脚蹼在原地蹦了一下* 哎，听见啦！奶蛙随叫随到。",
        ]);
        for seen in [
            "*用脚蹼啪嗒啪嗒踩了两下地面*哎，奶蛙在！哦购购，这回又要考我啥？",
            "*用脚蹼啪嗒啪嗒踩了两下地面* 哎，奶蛙在！哦购购，这回又要**啥",
            "*用脚蹼啪嗒啪嗒踩了两下地面* 哎，奶蛙在！",
            "*踞起脚蹼在原地蹦了一下* 哎，听见啦！奶蛙随叫随到。",
        ] {
            assert!(own.recognize("机器人", seen), "{seen}");
        }
    }

    /// 玩家照抄它的话来逗它，昵称不同，仍然要回应。
    #[test]
    fn a_player_repeating_its_words_still_gets_an_answer() {
        let line = "奶蛙在这儿候着呢，想听什么歌？";
        let mut own = said(&[line]);
        assert!(own.recognize("笨笨机器人", line));
        assert!(!own.recognize("玩家甲", line));
        // 昵称读错一个字还是它自己；同一句再说一遍也不会让照抄的人蒙混过去。
        own.remember(line);
        assert!(own.recognize("笨笨机器入", line));
        assert!(!own.recognize("玩家甲", line));
    }

    #[test]
    fn short_lines_must_match_exactly_and_old_lines_are_forgotten() {
        let mut own = said(&["奶蛙在呢"]);
        assert!(own.recognize("机器人", "奶蛙在呢！"));
        assert!(!own.recognize("机器人", "奶蛙在吗"));
        for index in 0..REMEMBERED_LINES {
            own.remember(&format!("第{index}句完全不同的话"));
        }
        assert!(!own.recognize("机器人", "奶蛙在呢"));
        own.remember("  ");
        assert!(!own.recognize("机器人", ""));
    }
}

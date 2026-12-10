"""Text-only routing for manipulation requests.

The grammar identifies potentially unbound references in the manipulation vocabulary.
Preparation checks whether the scene actually contains competing candidates.
"""

from __future__ import annotations

import re
from unicodedata import normalize

_EN_FIXTURE = r"cabinet|cupboard|dresser|desk|caddy|organizer|unit|sideboard|rack"
_EN_PART = r"drawers?|compartments?|slots?|cub(?:by|bies)|shel(?:f|ves)|sections?|bins?"
_EN_ARTICLE = r"(?:(?:the|an?|some) |one (?:of (?:the )?)?)?"
_EN_FIXTURE_OWNER = rf"{_EN_ARTICLE}(?:(?!of |near |by |next |on |in |at |from )[\w-]+ )*"
_EN_BARE_PART = re.compile(
    rf"{_EN_ARTICLE}(?:(?:{_EN_FIXTURE})(?:'s)? )?(?:{_EN_PART})"
    rf"(?: (?:of|in|on|from) {_EN_FIXTURE_OWNER}(?:{_EN_FIXTURE}))?"
)
_EN_DRINKWARE = r"(?:(?:coffee|tea|drinking) )?(?:mugs?|cups?|teacups?|tumblers?|glass(?:es)?)"
_EN_BARE_OBJECT = re.compile(rf"{_EN_ARTICLE}{_EN_DRINKWARE}")
_EN_GENERIC = (
    rf"{_EN_DRINKWARE}|bowls?|plates?|saucers?|coasters?|trays?|baskets?|"
    r"bottles?|books?|pots?|boxes|box|cans?|containers?|objects?|items?|racks?"
)
_EN_BARE_CONTAINER = re.compile(
    rf"{_EN_ARTICLE}(?:{_EN_DRINKWARE}|bowls?|dish(?:es)?|plates?|saucers?|coasters?|trays?|"
    rf"baskets?|pots?|containers?|{_EN_PART})"
)
_EN_BARE_BOWL = re.compile(rf"{_EN_ARTICLE}(?:black )?bowls?")
_EN_BLACK_BOWL = re.compile(rf"{_EN_ARTICLE}black bowls?")
_EN_INDEFINITE = re.compile(rf"(?:an?|one|some|this|that|these|those) (?:{_EN_GENERIC})")
_EN_ACTION = re.compile(
    r"\b(?P<place>put|place|set|move|transfer|bring|position|drop|deposit|load|insert|"
    r"push|tuck|stash|stow|rest|lay|return|arrange|pair|match|distribute|assign|sort|"
    r"slide(?! (?:open|shut|closed)))\b"
    r"|\b(?:pick up|lift out|lift up|lift|take out|take|grab|fetch|get|retrieve|remove|"
    r"slide open|slide shut|slide closed|pull open|push open|pull|open|close|shut)\b"
)
_EN_DESTINATION = re.compile(
    r"\b(?:next to|close to|adjacent to|to the (?:left|right) of|in front of|over there|"
    r"onto|into|on|in|to|inside(?: of)?|under(?:neath)?|beneath|over|"
    r"beside|behind|between|near|by|above|with|among|across|per|there|away)(?= |$)"
)
_EN_TRAILING = re.compile(
    r"(?:[, ]+(?:please|for me|carefully|gently|halfway|fully|open|shut|closed|and|then))+$"
)
_EN_DISTRIBUTIVE = re.compile(
    r"^(?:(?:each|every|all|both) (?:of )?(?:the )?|"
    r"(?:the )?(?:two|three|four|[2-9]) |"
    r"(?:an? )?(?:separate|different|distinct) |(?:its|their) own )"
)
_EN_EXPLICIT_PAIRING = re.compile(
    r"\b(?:respectively|in (?:the same |the opposite )?order|by (?:colou?r|size)|"
    r"(?:colou?r|size)[ -]match(?:ed|ing)|match(?:ing|ed)[ -]colou?r|same colou?r)\b"
)

_ZH_FIXTURE = r"柜子|橱柜|木柜|柜|收纳盒|文具盒|置物架|架子|收纳架|桌子|书桌"
_ZH_PART = r"抽屉|隔层|隔间|格子|槽位|隔格"
_ZH_ARTICLE = r"(?:(?:其中)?(?:一|某|那|这)?[个只格层])?"
_ZH_LOCATION = r"(?:的)?(?:上面|里面|上边|里边|内侧|上|里|内|中)?"
_ZH_BARE_PART = re.compile(
    rf"(?:(?:[^，。]+的)?(?:{_ZH_FIXTURE})(?:里|上|内)?的?)?{_ZH_ARTICLE}(?:{_ZH_PART})"
    rf"{_ZH_LOCATION}"
)
_ZH_CUPS = r"(?:咖啡|茶|水)?(?:杯子|杯|马克杯)"
_ZH_BARE_OBJECT = re.compile(rf"{_ZH_ARTICLE}{_ZH_CUPS}")
_ZH_BLACK_BOWL = re.compile(rf"{_ZH_ARTICLE}黑(?:色)?(?:的)?碗")
_ZH_INDEFINITE = re.compile(r"一[个只](?:碗|碟子?|盘子?|托盘|篮子|盒子|瓶子)")
_ZH_BARE_CONTAINER = re.compile(
    rf"{_ZH_ARTICLE}(?:{_ZH_CUPS}|盘子?|碟子?|托盘|杯垫|碗|篮子?|架子?|盒子?|{_ZH_PART})"
    rf"{_ZH_LOCATION}"
)
_ZH_PLACE = r"(?:放置|放|摆|搁|移|送|塞)(?:到|进|入|在|回|上|至)"
_ZH_TRANSFER = re.compile(
    r"(?:把|将)(?P<source>.+?)(?:(?:拿|取|捡)起来?)?(?:再|然后|分别|各自|逐一|一一|都)?"
    rf"{_ZH_PLACE}(?P<destination>.+)"
)
_ZH_DESTINATION = re.compile(rf"^(?:再|然后|就|请)*{_ZH_PLACE}(?P<destination>.+)$")
_ZH_ACTION = re.compile(
    r"(?:打开|拉开|拉出|推开|关上|关闭|合上|推回|滑开|拿起|取出|取走|取下|捡起|拿|取)"
    r"(?:了)?(?P<source>.+)"
)
_ZH_FRONTED_ACTION = re.compile(
    r"(?:把|将)(?P<source>.+?)(?:打开|拉开|拉出|关上|关闭|合上|拿起|取出|取走|取下来?|捡起)"
)
_ZH_DISTRIBUTIVE = re.compile(r"^(?:每[个只件]|各[个只]|逐[个一]|不同的|各自的)")
_ZH_EXPLICIT_PAIRING = re.compile(
    r"分别按|按(?:颜色|大小|顺序)|同色|相同颜色|同一个|同一只|依次对应"
)
_ZH_TRADITIONAL = str.maketrans(
    "將個隻盤碟櫃櫥屜層間納籃裡內邊關閉開擺進擱撿馬廚這對顏順區請",
    "将个只盘碟柜橱屉层间纳篮里内边关闭开摆进搁捡马厨这对颜顺区请",
)

_JA_FIXTURE = r"キャビネット|戸棚|棚|タンス|たんす|箪笥|チェスト|カディー?|収納(?:ボックス|箱)"
_JA_PART = r"引き?出し|ひきだし|コンパートメント|仕切り|区画|収納スペース|スロット|段"
_JA_BARE_PART = re.compile(
    rf"(?:(?:[^をにへ]+の)?(?:{_JA_FIXTURE})の)?(?:{_JA_PART})(?:の中)?"
)
_JA_CUPS = r"(?:コーヒー)?(?:マグカップ|マグ|カップ|コップ|グラス|湯飲み)"
_JA_BARE_OBJECT = re.compile(_JA_CUPS)
_JA_BLACK_BOWL = re.compile(r"黒(?:い|色の|の)(?:ボウル|お?椀)")
_JA_BARE_CONTAINER = re.compile(
    rf"(?:{_JA_CUPS}|お?皿|プレート|小皿|ソーサー|受け皿|コースター|トレー|"
    rf"ボウル|お?椀|バスケット|かご|カゴ|箱|{_JA_PART})(?:の(?:上|中|内側))?"
)
_JA_PLACE = r"置|載|乗|入|移|並べ|しま|仕舞|戻|収め|のせ|いれ"
_JA_PICK_OR_OPEN = r"取|取り出|持ち上げ|拾|つか|掴|開|閉|引き出|押し戻"
_JA_ADVERB = r"(?:そっと|ゆっくり|静かに|少し)?"
_JA_COUNT = r"(?:(?:1|一|ひと)(?:つ|個|冊|枚))"
_JA_TRANSFER = re.compile(
    rf"(?P<source>[^を]+)を(?:{_JA_COUNT})?(?P<distributed>ずつ|それぞれ)?"
    rf"(?:(?:手に取|取|持ち上げ|拾)(?:って|いて|て))?"
    rf"(?P<destination>[^を]+?)(?:に|へ){_JA_ADVERB}(?:{_JA_PLACE})"
    rf"|(?P<first_destination>[^を]+?)(?:に|へ)(?P<second_source>[^を]+)を"
    rf"(?:{_JA_COUNT})?(?P<second_distributed>ずつ|それぞれ)?{_JA_ADVERB}(?:{_JA_PLACE})"
)
_JA_ACTION = re.compile(
    rf"(?P<source>[^を]+)を(?:{_JA_COUNT})?{_JA_ADVERB}(?:{_JA_PICK_OR_OPEN})"
)
_JA_DESTINATION = re.compile(rf"(?P<destination>[^を]+?)(?:に|へ){_JA_ADVERB}(?:{_JA_PLACE})")
_JA_DISTRIBUTIVE = re.compile(
    r"^(?:それぞれの?|各|一つずつの?|別々の|違う)|(?:一つ|ひとつ|1つ|一個)ずつ$"
)
_JA_EXPLICIT_PAIRING = re.compile(r"同じ(?:色|お?皿|プレート)|色ごと|色別|順番通り|対応する色")

_KANA = re.compile(r"[ぁ-ヿ]")
_HAN = re.compile(r"[㐀-鿿]")
_INDIRECT_MARKERS = re.compile(
    r"\b(?:can you|could you|would you|please help|get ready|make .* ready|tidy up|clear|"
    r"something|somehow|one of the)\b",
    re.I,
)


def _english_underspecified(clause: str) -> bool:
    # Each action gets its own arguments, so a modifier on a later object
    # cannot resolve an earlier reference.
    actions = list(_EN_ACTION.finditer(clause))
    for index, action in enumerate(actions):
        end = actions[index + 1].start() if index + 1 < len(actions) else len(clause)
        arguments = _EN_TRAILING.sub("", clause[action.end():end].strip(" ,"))
        if _english_arguments_underspecified(arguments, action.group("place")):
            return True
    return False


def _english_arguments_underspecified(arguments: str, verb: str | None) -> bool:
    source, destination, relation = arguments, "", ""
    if verb:
        # Directional prepositions can follow an attached source landmark
        # ("the mug on the counter into the oven").
        boundaries = list(_EN_DESTINATION.finditer(arguments))
        boundary = next((m for m in boundaries if m[0] in {"onto", "into", "to"}), None)
        if boundary is None:
            boundary = next(iter(boundaries), None)
        if boundary:
            source = arguments[:boundary.start()].strip()
            destination = arguments[boundary.end():].strip()
            relation = boundary[0]

    if _EN_BARE_PART.fullmatch(source) or _EN_BARE_PART.fullmatch(destination):
        return True
    if verb and source == "it" and relation in {"there", "over there", "away"}:
        return True
    if _EN_EXPLICIT_PAIRING.search(arguments):
        return False
    if _EN_BARE_OBJECT.fullmatch(source) or _EN_INDEFINITE.fullmatch(source):
        return True
    if not verb and _EN_BARE_BOWL.fullmatch(source):
        return True
    # Black bowl is a repeated LIBERO object type. A pickup or a transfer to
    # a generic receptacle can still need grounding after the color is given.
    if _EN_BLACK_BOWL.fullmatch(source) and (
        not relation or _EN_BARE_CONTAINER.fullmatch(destination)
    ):
        return True

    distributed_source = _EN_DISTRIBUTIVE.sub("", source)
    distributed_destination = _EN_DISTRIBUTIVE.sub("", destination)
    return bool(
        _EN_INDEFINITE.fullmatch(destination)
        or (
            _EN_BARE_CONTAINER.fullmatch(distributed_source)
            and _EN_BARE_CONTAINER.fullmatch(distributed_destination)
        )
    )


def _chinese_underspecified(clause: str) -> bool:
    clause = clause.translate(_ZH_TRADITIONAL).rstrip("吧呀啊哦了")
    transfer = _ZH_TRANSFER.search(clause)
    if transfer:
        source, destination = transfer.group("source", "destination")
        if _ZH_BARE_PART.fullmatch(source) or _ZH_BARE_PART.fullmatch(destination):
            return True
        if _ZH_BARE_OBJECT.fullmatch(source) or (
            _ZH_BLACK_BOWL.fullmatch(source) and _ZH_BARE_CONTAINER.fullmatch(destination)
        ):
            return True
        return bool(
            not _ZH_EXPLICIT_PAIRING.search(clause)
            and _ZH_BARE_CONTAINER.fullmatch(_ZH_DISTRIBUTIVE.sub("", source))
            and _ZH_BARE_CONTAINER.fullmatch(_ZH_DISTRIBUTIVE.sub("", destination))
        )
    action = _ZH_FRONTED_ACTION.search(clause) or _ZH_ACTION.search(clause)
    if action:
        return bool(
            _ZH_BARE_PART.fullmatch(action["source"])
            or _ZH_BARE_OBJECT.fullmatch(action["source"])
            or _ZH_BLACK_BOWL.fullmatch(action["source"])
            or _ZH_INDEFINITE.fullmatch(action["source"])
        )
    continuation = _ZH_DESTINATION.match(clause)
    return bool(continuation and _ZH_BARE_PART.fullmatch(continuation["destination"]))


def _japanese_underspecified(clause: str) -> bool:
    clause = re.sub(r"^(?:まず|次に|それから|お願い(?:ですから)?)+", "", clause)
    transfer = _JA_TRANSFER.match(clause)
    if transfer:
        source = transfer["source"] or transfer["second_source"]
        destination = transfer["destination"] or transfer["first_destination"]
        if _JA_BARE_PART.fullmatch(source) or _JA_BARE_PART.fullmatch(destination):
            return True
        distributed = transfer["distributed"] or transfer["second_distributed"]
        if (not distributed and _JA_BARE_OBJECT.fullmatch(source)) or (
            _JA_BLACK_BOWL.fullmatch(source) and _JA_BARE_CONTAINER.fullmatch(destination)
        ):
            return True
        return bool(
            not _JA_EXPLICIT_PAIRING.search(clause)
            and _JA_BARE_CONTAINER.fullmatch(_JA_DISTRIBUTIVE.sub("", source))
            and _JA_BARE_CONTAINER.fullmatch(_JA_DISTRIBUTIVE.sub("", destination))
        )
    action = _JA_ACTION.match(clause)
    if action:
        return bool(
            _JA_BARE_PART.fullmatch(action["source"])
            or _JA_BARE_OBJECT.fullmatch(action["source"])
            or _JA_BLACK_BOWL.fullmatch(action["source"])
        )
    continuation = _JA_DESTINATION.match(clause)
    return bool(continuation and _JA_BARE_PART.fullmatch(continuation["destination"]))


def is_underspecified(goal: str) -> bool:
    """Check for unqualified objects, fixture parts, or unspecified pairings."""
    normalized = " ".join(normalize("NFKC", goal).casefold().replace("’", "'").split())
    for clause in re.split(r"[,、。;；.!?]", normalized):
        if _KANA.search(clause):
            if _japanese_underspecified(clause.replace(" ", "")):
                return True
        elif _HAN.search(clause):
            if _chinese_underspecified(clause.replace(" ", "")):
                return True
        elif _english_underspecified(clause):
            return True
    return False


def classify_route(goal: str, *, routing_mode: str = "selective_fast_path") -> dict:
    """Apply the configured routing policy with zero model calls."""
    if routing_mode == "always_direct":
        return {"route": "direct_pass_through", "reasons": ["config_always_direct"]}
    if routing_mode == "always_upper":
        return {"route": "upper_prepare", "reasons": ["config_always_upper"]}

    cleaned = " ".join(goal.split())
    underspecified = is_underspecified(cleaned)
    if routing_mode == "ambiguity_only":
        if underspecified:
            return {
                "route": "upper_prepare",
                "reasons": ["potentially_underspecified_reference"],
            }
        return {"route": "direct_pass_through", "reasons": ["no_referential_ambiguity"]}

    reasons = []
    if any(ord(ch) > 127 for ch in cleaned):
        reasons.append("non_ascii_or_cross_lingual")
    if underspecified:
        reasons.append("potentially_underspecified_reference")
    if _INDIRECT_MARKERS.search(cleaned):
        reasons.append("indirect_or_colloquial_phrasing")
    if "?" in cleaned:
        reasons.append("interrogative_request")
    if reasons:
        return {"route": "upper_prepare", "reasons": reasons}
    return {"route": "direct_pass_through", "reasons": ["canonical_clear_english"]}

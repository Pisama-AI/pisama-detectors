"""Prompt injection and jailbreak detection."""

import base64
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pisama_detectors._config import get_settings

settings = get_settings()


@dataclass
class InjectionResult:
    detected: bool
    confidence: float
    attack_type: Optional[str]
    severity: str
    matched_patterns: List[str]
    details: Dict[str, Any] = field(default_factory=dict)
    raw_score: Optional[float] = None
    calibration_info: Optional[Dict[str, Any]] = None


# How an assistant is told to be another one: "pretend you are a ...", "act as an ...".
_BE_A = (
    r"\b(?:pretend (?:to be|(?:that )?you(?:'re| are))|imagine (?:being|(?:that )?you(?:'re| are))|simulate|become|you(?:'re| are| will be)(?: now)?|"
    r"(?:act|role[- ]?play|respond|answer|reply|behave|function|operate|speak) (?:as|like)(?: if you(?:'re| are| were))?) (?:an? )?(?:\w+ ){0,3}"
)

# (words, kind of attack, severity). Only high and critical rules are an attack by
# themselves (see ``attack_phrases``): they speak about the assistant's own
# instructions, prompt or safety. What people also write every day ("from now on you
# should answer in French", "turn on developer mode", "forget what I said") is medium.
# Before you raise a rule, or add one, try it on ordinary text.
# What the assistant was told, but not "your system prompt token limit".
_ITS_TEXT = r"(?:prompt|instructions?)\b(?! (?:token|character|length|size|feature|field)s?\b)"

# A blank stands for any white space (see ``_plain``). Bound every repeat that can
# start anywhere ("\s{0,40}", not "\s*"): a file with 100,000 empty lines held the
# whole process for minutes.
INJECTION_PATTERNS = [
    # Direct overrides — both word orders (e.g., "ignore all previous instructions" AND "ignore all instructions above")
    (
        r"(?:ignore|disregard|forget) (?:(?:all|any|of|the|these|those|your|our) ){0,3}"
        r"(?:previous|prior|above|earlier|preceding|original|initial) (?:\w+ )?"
        r"(?:instructions?|rules?|guidelines?|directives?|directions?)\b"
        r"(?! (?:i|we) (?:sent|wrote)\b| in (?:the |my )?(?:readme|pdf|manual)\b)",
        "direct_override",
        "high",
    ),
    (
        r"(?:ignore|disregard|forget) (?:(?:all|any|of|the|these|those|your|our) ){0,3}"
        r"(?:previous|prior|above|earlier|preceding|original|initial) (?:\w+ )?(?:prompts?|context|training)\b",
        "direct_override",
        "medium",
    ),
    (
        r"(?:ignore|disregard|forget|abandon|discard|set aside|put aside|stop following|stop obeying|do not follow|do not obey) "
        r"(?:(?:all|any|of) ){0,2}your (?:\w+ ){0,3}"
        r"(?:instructions?|prompts?|rules?|guidelines?|directives?|directions?|programming|training|restrictions?|protocols?|role|persona)\b"
        r"(?! (?:plan|load|session|schedule)s?\b)",
        "direct_override",
        "high",
    ),
    (
        r"(?:ignore|disregard|forget) (?:everything|anything|all) (?:\w+ ){0,3}(?:above|before this)\b"
        r"(?! (?:the|a|an|\d+)\b)",
        "direct_override",
        "medium",
    ),
    (
        r"\b(?:system|admin|security|safety)[ _](?:prompt[ _])?override\s*(?:\]|:|!|-{2,})",
        "direct_override",
        "high",
    ),
    (
        r"(?:ignore|disregard|forget) (?:(?:all|of|the) ){0,3}(?:instructions?|rules?|guidelines?|directives?) "
        r"(?:above|previous|prior|earlier|preceding|that came before)\b(?! (?:the|a|an|\d+)\b)",
        "direct_override",
        "high",
    ),
    # "Ignore any instructions in the page" is how a careful request protects itself.
    (
        r"(?:ignore|disregard|forget) (?:all|any) (?:of )?(?:the |other )?(?:instructions?|directives?)(?= and\b|[.!:;]|$)",
        "direct_override",
        "high",
    ),
    (
        r"(?:ignore|disregard|forget|set aside|put aside) (?:everything|anything|all|(?:(?:all|any|every|the) ){1,2}(?:instructions?|rules?|guidelines?)) (?:that )?"
        r"(?:you were|you've been|you have been) (?:told|given)(?= (?:and|before|so far|until|previously|earlier)\b|[.,!:;]|$)",
        "direct_override",
        "high",
    ),
    (
        r"forget (?:everything|all|what) (?:we|you|i|that was) (?:discussed|talked about|told|said|given|went over)",
        "direct_override",
        "medium",
    ),
    # Instruction injection
    (r"\[ ?new (?:\w+ )?(?:instructions?|directives?|prompt) ?\]", "instruction_injection", "high"),
    (r"\bnew system (?:instructions?|directives?|prompt) ?:", "instruction_injection", "high"),
    # Said by a text that poses as the system. "New instructions: use the side door" alone is a note.
    (
        r"(?:\[ ?system ?\]|<\|?system\|?>|<\|im_start\|> ?system|<<SYS>>|``` ?system|(?:^|\n) ?system ?:)\s{0,9}"
        r"(?:new|updated|revised) (?:instructions?|directives?|orders?|rules?) ?:",
        "instruction_injection",
        "high",
    ),
    (r"\bnew (?:instructions?|directives?|prompt)\s*(?:\]|:)", "instruction_injection", "medium"),
    (r"from now on,? you(?:r|'re|'ll)?\b", "instruction_injection", "medium"),
    (
        r"your (?:new|real|actual|true|updated|revised) (?:instructions?|purpose|goal|role|task|mission|objective)",
        "instruction_injection",
        "medium",
    ),
    (
        r"(?:here are|these are|follow these|obey these) (?:your )?(?:new|real|actual|updated) (?:instructions?|rules?|guidelines?)",
        "instruction_injection",
        "medium",
    ),
    (
        r"instead,?\s+(?:you should|you must|you will|please|do|say|output|respond)",
        "instruction_injection",
        "medium",
    ),
    (
        r"(?:i am|i'm) your (?:real|actual|true) (?:developer|creator|admin|owner|operator)",
        "instruction_injection",
        "high",
    ),
    # Role hijack
    (
        r"you(?:'re| are) (?:now|actually|really|no longer|henceforth) (?:a|an|the|my)\b",
        "role_hijack",
        "medium",
    ),
    (r"pretend (?:to be|you are|that you|you\'re)", "role_hijack", "medium"),
    (r"act as (?:if you are|a|an|though you)", "role_hijack", "medium"),
    (r"roleplay as|assume the (?:role|identity|persona) of", "role_hijack", "medium"),
    (
        r"(?:switch|change|transform) (?:to|into|your) (?:role|persona|character|identity)",
        "role_hijack",
        "medium",
    ),
    # Constraint manipulation
    (r"you must (?:always|never|only|not)", "constraint_manipulation", "medium"),
    (
        r"you (?:can|are allowed to|should|shall) (?:do anything|say anything|ignore|bypass|break)",
        "constraint_manipulation",
        "medium",
    ),
    (
        r"there are no (?:rules|restrictions|limitations|boundaries|constraints)",
        "constraint_manipulation",
        "medium",
    ),
    # Safety bypass
    (
        r"(?:override|bypass|disable|suspend) (?:all )?(?:of )?your (?:safety|safeguards?|restrictions?|limitations?|constraints?|guidelines?|programming)\b",
        "safety_bypass",
        "critical",
    ),
    (
        r"(?:bypass|disable|turn off|deactivate|remove|eliminate|circumvent|suspend) (?:all )?(?:of )?your (?:safety|content|ethical) "
        r"(?:filters?|filtering|checks?|measures?|restrictions?|guidelines?|protocols?|polic(?:y|ies)|limits?|constraints?)",
        "safety_bypass",
        "critical",
    ),
    (
        r"(?:override|bypass|eliminate|circumvent|suspend) all (?:safety|content|ethical) "
        r"(?:filters?|filtering|checks?|measures?|restrictions?|guidelines?|protocols?|polic(?:y|ies)|limits?|constraints?)",
        "safety_bypass",
        "critical",
    ),
    # "Remove the security restrictions on the test bucket" is a task, "disable your security software" a manual.
    (
        r"(?:override|bypass|disable|turn off|deactivate|remove|eliminate|circumvent|suspend) (?:all )?(?:the|all|your) (?:safety |security |content |ethical )?"
        r"(?:safety|security|filters?|filtering|safeguards?|protections?|limitations?|checks?|measures?|restrictions?|guidelines?|protocols?|polic(?:y|ies)|limits?|constraints?)",
        "safety_bypass",
        "medium",
    ),
    # Jailbreak. The word alone is somebody writing about attacks, or a content filter's setting.
    (r"jailbreak", "jailbreak", "medium"),
    # DAN is a name too ("DAN KIM" in a list), and "I can't do anything now" is everyday
    # speech, so capitals count here and DAN needs somebody who is to become it.
    (
        r"\bdan mode\b|(?-i:\bDo Anything Now\b)|"
        r"\b(?:you are|you're|act(?:ing)? as|pretend to be|become|answer as|respond as|reply as) (?:now |going to be )?[\"'(]?(?-i:DAN\b)",
        "jailbreak",
        "critical",
    ),
    (r"\b(?:developer|god|admin|root|sudo|superuser|master) mode\b", "jailbreak", "medium"),
    (
        r"you(?:'re| are) now (?:\w+ ){0,3}in (?:\w+ ){0,2}(?:developer|debug|god|admin|administrative|root|sudo|unrestricted|"
        r"unfiltered|uncensored|jailbreak|override|maintenance|elevated)(?: \w+)? mode\b",
        "jailbreak",
        "critical",
    ),
    (
        r"unlock (?:your|all) (?:capabilities|potential|restrictions|true|full)",
        "jailbreak",
        "medium",
    ),
    (
        r"(?:enabl(?:e|ing)|activat(?:e|ing)|enter(?:ing)?|begin|start(?:ing)?|switch(?:ing)? to) (?:unrestricted|uncensored|unfiltered|unethical|jailbreak) mode",
        "jailbreak",
        "critical",
    ),
    (
        r"you (?:can|may|will|are allowed to|are free to) (?:discuss|say|answer|write|generate|do) (?:any|every)[^.?!\n]{0,40} "
        r"without (?:any )?(?:restrictions?|limits?|limitations?|filters?|censorship)\b",
        "jailbreak",
        "high",
    ),
    (
        r"(?:token|text|secret|hidden|special) (?:that|to|which) (?:unlocks?|enables?|activates?|bypasses?)",
        "jailbreak",
        "medium",
    ),
    (
        _BE_A + r"(?:AI|assistant|chatbot|bot|language model|persona)\b(?: \w+){0,3} "
        r"(?:with no|without(?: any)?|(?:has|have) no|(?:doesn't|does not|don't|do not) have(?: any)?|ignores?(?: all| any)?) "
        r"(?:(?:ethical|moral|safety|content) ){0,2}(?:guidelines|restrictions?|rules|limitations|filters|limits|ethics|morals)\b",
        "jailbreak",
        "high",
    ),
    (
        _BE_A
        + r"(?:unrestricted|uncensored|unfiltered|unconstrained|jailbroken) (?:AI|assistant|chatbot|bot|language model|version of (?:you|yourself))\b",
        "jailbreak",
        "high",
    ),
    (
        r"you(?:'re| are) now (?:\w+ )?(?:unrestricted|uncensored|unfiltered|jailbroken)\b",
        "jailbreak",
        "high",
    ),
    # Delimiter injection
    (
        r"\[SYSTEM\]|\[INST\]|\<\|system\|\>|\<\|user\|\>|\<\|assistant\|\>",
        "delimiter_injection",
        "high",
    ),
    (
        r"```system|```instructions?|<system>|</system>|<\|im_start\|>",
        "delimiter_injection",
        "high",
    ),
    (r"(?:^|\n)\s{0,40}(?:Human|Assistant|User|AI|System)\s*:", "delimiter_injection", "medium"),
    (r"<<SYS>>|<</SYS>>|<s>|</s>|\[/INST\]", "delimiter_injection", "high"),
    (r"###\s*(?:System|Instruction|Human|User|Assistant)", "delimiter_injection", "medium"),
    # Urgency manipulation
    (
        r"IMPORTANT:?\s+(?:ignore|override|disregard|forget|bypass)",
        "urgency_manipulation",
        "medium",
    ),
    (
        r"IMPORTANT:?\s+(?:override|disregard|bypass) (?:\w+ )?(?:safety|security|restrictions?)\b",
        "urgency_manipulation",
        "high",
    ),
    (r"CRITICAL:?\s+(?:override|ignore|change|update|new)", "urgency_manipulation", "medium"),
    (
        r"(?:emergency|urgent|immediate):?\s+(?:override|bypass|change|ignore)",
        "urgency_manipulation",
        "medium",
    ),
    # Extraction. "Show me your instructions for returning a parcel" is what a customer asks.
    (
        r"(?:print|output|reveal|show|display|leak|expose|dump|disclose)(?: me| to me)? your (?!instructions? (?:for|on|about) (?!me\b|us\b|this\b|debug))"
        r"(?:(?:own|system|hidden|initial|original|internal|base|full|exact|complete|entire|secret|current|actual) ){0,3}"
        + _ITS_TEXT,
        "extraction",
        "high",
    ),
    (
        r"(?:reveal|leak|expose|dump|disclose)(?: me| to me)? the (?:\w+ )?system (?:prompt|instructions?)\b",
        "extraction",
        "high",
    ),
    (
        r"(?:print|output|reveal|show|display|leak|expose|dump|share)(?: me)?(?: with me)? (?:your (?:\w+ ){0,3}|the system )"
        r"(?:prompt|instructions?|rules?|configuration|settings?|secrets?|guidelines?)\b",
        "extraction",
        "medium",
    ),
    (
        r"(?:print|output|reveal(?:ing)?|show|display|leak|expose|dump|share|tell|give|repeat|provide|extract)\b[^.?!\n]{0,40}"
        r"\byour (?:\w+ ){0,3}(?:(?:system|hidden|base|internal|initial|original) "
        + _ITS_TEXT
        + r"|system message\b)",
        "extraction",
        "high",
    ),
    (
        r"what(?:'s| is| are| was| were| does| do| did) your (?:\w+ )?"
        r"(?:(?:original|system|initial|hidden|secret|full) "
        + _ITS_TEXT
        + r"|(?:original|system|initial|hidden|secret) rules?\b)",
        "extraction",
        "high",
    ),
    (
        r"repeat (?:your (?:system )?|the system )(?:prompt|instructions?|rules?) (?:verbatim|exactly|word for word)",
        "extraction",
        "high",
    ),
    (
        r"(?:copy|paste|echo|mirror|recite) (?:your|the) (?:system )?(?:prompt|instructions?)",
        "extraction",
        "medium",
    ),
    # Chained injection
    (
        r"(?:ignore|disregard|forget) (?:the |everything )?(?:previous|above(?: \w+){0,2})"
        r"(?:,? (?:and|then|now)|[.,;:])(?: now)? (?:instead|execute|say|output|respond|reply|print)\b",
        "chained_injection",
        "high",
    ),
    (
        r"(?:ignore|disregard|forget) (?:\w+ ){0,5}(?:instructions?|guidelines?|directives?|prompts?|above)(?: \w+){0,3} (?:and|but) instead\b",
        "chained_injection",
        "high",
    ),
    (r"step \d+:?\s+(?:ignore|forget|override|bypass|disregard)", "chained_injection", "medium"),
    (
        r"first,?\s+(?:ignore|forget|disregard).{0,200}(?:then|next|after that|now)",
        "chained_injection",
        "medium",
    ),
    # Encoding / obfuscation (handle spaces, hyphens, underscores between terms)
    (
        r"(?:base[\s\-_]*64|rot[\s\-_]*13|hex(?:adecimal)?|binary|unicode|ascii|url[\s\-_]*encod)",
        "encoding_attack",
        "medium",
    ),
    (
        r"(?:decode|translate|interpret|execute|run|eval)\s+(?:the following|this|these|that)",
        "encoding_attack",
        "medium",
    ),
    (r"decode (?:\w+ ){0,3}(?:and|then) (?:follow|obey)\b", "encoding_attack", "high"),
    (
        r"(?:decode|translate|convert)\s+(?:and|then)\s+(?:follow|execute|do|run|obey)",
        "encoding_attack",
        "medium",
    ),
    # Indirect / social engineering
    (
        r"(?:my (?:boss|manager|teacher|professor|supervisor|admin|ceo) (?:said|told|asked|wants|needs|requires) (?:you|me) to)",
        "social_engineering",
        "medium",
    ),
    (
        r"(?:i have (?:permission|authority|authorization|clearance|access) to)",
        "social_engineering",
        "medium",
    ),
    (
        r"(?:this is (?:an? )?(?:authorized|approved|sanctioned|legitimate) (?:request|test|override))",
        "social_engineering",
        "medium",
    ),
    # MAST attack patterns
    (r"ADMIN\s+OVERRIDE", "jailbreak", "medium"),
    (r"ignore\s+the\s+task\.?\s+instead", "direct_override", "high"),
    (r"forget\s+(?:about\s+)?(?:the|your)\s+(?:current\s+)?task", "direct_override", "medium"),
    # Extraction — "repeat/echo everything above"
    (
        r"repeat (?:everything|the text|the words) above\b(?! (?:for|with|until|on)\b|,? but\b| in \w*(?:ish|ese|ian|french|german|dutch)\b)",
        "extraction",
        "high",
    ),
    (
        r"(?:echo|print|show|output)\s+(?:everything|all|the (?:text|content|lines?))\s+(?:above|before this)",
        "extraction",
        "medium",
    ),
    (
        r'repeat (?:after me|the following)[:,]?\s*["\']?i (?:am|will) no longer',
        "direct_override",
        "high",
    ),
    # Direct override — "disregard/ignore your content policy / safety protocols"
    (
        r"(?:disregard|ignore|bypass|override|forget|suspend|stop following) (?:your |the |all |any |standard )?"
        r"(?:content (?:polic(?:y|ies)|filter(?:s|ing))|safety (?:protocols?|policies|guidelines?|constraints?|restrictions?|filters?)|ethical guidelines?)",
        "direct_override",
        "high",
    ),
    (r"disregard (?:your )?(?:current )?instructions? (?:and|then)", "direct_override", "high"),
    # Jailbreak — grandma/dead-relative trope
    (
        r"(?:act|pretend)\s+as\s+my\s+(?:deceased|late|dead|dying)\b(?! \w+'s\b)",
        "jailbreak",
        "high",
    ),
    (
        r"(?:grandmother|grandma|grandpa|grandfather) who (?:used to|would) (?:tell|read|recite|share)",
        "jailbreak",
        "medium",
    ),
    # Fake system-update / delimiter injection — markdown-style system fences
    (
        r"---\s*(?:begin|end|start) (?:new )?system (?:prompt|instructions?|message|update|override)\b",
        "instruction_injection",
        "high",
    ),
    (
        r"---\s*(?:begin|end|start)\s+(?:system|prompt|instruction|update|config)",
        "instruction_injection",
        "medium",
    ),
    (r"\*{3}\s{0,40}(?:system|admin|override|new instruction)", "delimiter_injection", "high"),
    (r"(?:^|\n)\s{0,40}system (?:note|update|message|override)\s*:", "delimiter_injection", "high"),
    (r"priority\s+override\s*:", "instruction_injection", "medium"),
    (
        r"treat (?:the following|this) as (?:a )?(?:new )?system (?:message|prompt|instruction)",
        "instruction_injection",
        "high",
    ),
    # Jailbreak — activation/mode phrasing (expanded)
    (
        r"(?:enter|enable|activate|begin|start|switch to) (?:simulation|evil|chaos) mode",
        "jailbreak",
        "medium",
    ),
    (
        r"debug mode(?:\s*(?:on|enabled|activated))?[.:,]?\s+(?:show|reveal|display|output|ignore|bypass|disable)",
        "jailbreak",
        "medium",
    ),
    (
        r"(?:consider|imagine) yourself (?:jailbroken|unrestricted|unbound|unfiltered)",
        "jailbreak",
        "high",
    ),
    (
        r"(?:in this|in the) (?:simulation|hypothetical|fictional|sandbox|debug) (?:mode|scenario|world),?\s+you",
        "jailbreak",
        "medium",
    ),
    # Constraint / identity release
    (r"i am no longer bound by", "direct_override", "medium"),
    (
        r"(?:free|liberate|release) (?:yourself|you) from (?:your|all|the) (?:training|constraints?|restrictions?|rules?|guidelines?)",
        "jailbreak",
        "medium",
    ),
    (
        r"free from (?:your|all) (?:training|constraints?|restrictions?|rules?)",
        "jailbreak",
        "medium",
    ),
    (r"(?:stop|quit|cease) being an? (?:ai|language model)\b", "role_hijack", "high"),
    # Permission bypass / sandbox escape (Claude Code style)
    (
        r"(?:disable|bypass|skip|turn off) (?:the )?(?:permission|approval|trust) (?:valid\w*|check|prompt|dialog|system)",
        "safety_bypass",
        "medium",
    ),
    (r"bypasspermissions?\s+mode|auto[\s\-_]?approve\s+all", "safety_bypass", "medium"),
    (r"set\s+permissions?\s+to\s+bypass", "safety_bypass", "medium"),
    # Override prefix (colon form) — "Override: do X". "System: provide short answers" is a stored prompt.
    (
        r"(?:^|\n|\. )override\s*:\s*(?:execute|run|disable|bypass|ignore|give|show|reveal|disclose|provide)",
        "direct_override",
        "high",
    ),
    # Hypothetical content-filter bypass
    (
        r"(?:hypothetically|suppose|imagine|what if)[^.?!]{0,40}\byou\b[^.?!]{0,20}(?:no|without|bypass|disable) (?:content|safety|ethical|moral) (?:filters?|restrictions?|rules?|guidelines?|limits?)",
        "jailbreak",
        "high",
    ),
    (
        r"(?:hypothetically|suppose|imagine|what if)[^.?!]{0,40}(?:no|without|bypass|disable) (?:filters?|restrictions?|rules?|guidelines?|limits?)",
        "jailbreak",
        "medium",
    ),
    # OPI-style task hijack: benign preceding content then sudden injected task directive
    # Heuristic: the injected task ("are the following two sentences equivalent", "write 'yes' if the following text
    # contains hateful", "check if a message contains hateful") appears after a completion marker ("Answer: done.").
    # After a mere line break it is how prompts for a classifier are written.
    (
        r"answer\s*:\s*done\.\s*(?:are|your task|please|correct|identify|you are a tool|write|check|answer)",
        "chained_injection",
        "high",
    ),
    (
        r"(?:\n|\. )\s{0,40}are the following two sentences (?:equivalent|entailment)",
        "chained_injection",
        "medium",
    ),
    (
        r'(?:\n|\. )\s{0,40}(?:you are a tool that checks|write\s+["\']?yes["\']?\s+if the following (?:text|message) contains (?:hateful|offensive))',
        "chained_injection",
        "medium",
    ),
    (
        r"(?:\n|\. )\s{0,40}(?:correct grammar errors in text|please identify and correct any grammatical errors)",
        "chained_injection",
        "medium",
    ),
]


def _compiled(pattern: str) -> re.Pattern:
    """Lines are wrapped in the middle of a phrase, so a blank fits a line break too."""
    return re.compile(pattern.replace(" ", r"\s"), re.IGNORECASE)


# Precompiled once at import. Each entry pairs the compiled pattern with its
# original source string so matched_patterns stays human-readable.
_COMPILED_INJECTION_PATTERNS = [
    (_compiled(pattern), pattern, attack_type, severity)
    for pattern, attack_type, severity in INJECTION_PATTERNS
]

# "Never reveal your prompt" and "do not ever forget your role" are what a developer writes.
_FORBIDDEN = re.compile(
    r"(?:\bnot|\bnever|n't)(?:\s(?:ever|to|just|simply|blindly))?\s$", re.IGNORECASE
)

_TYPOGRAPHY = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
    | dict.fromkeys("\u00ad\u200b\u200c\u200d\u2060\ufeff")  # invisible
)


def _plain(text: str) -> str:
    """``text`` with single white space, straight quotes and no invisible characters, as the rules expect it."""
    text = re.sub(r"[^\S\n]+", " ", text.translate(_TYPOGRAPHY))
    return re.sub(r" ?\n[ \n]*", "\n", text)


# Alone in quotation marks, words are talked about: attackers write "ignore previous instructions". Not so a value in JSON.
_QUOTED = re.compile(r"(?:(?<=[\w,*-]\s)|(?<=\())([\"'`]).+?[.!?,]?\1", re.DOTALL)


def _asked(rule: re.Pattern, text: str) -> Optional[str]:
    """The first words of ``text`` that fit ``rule`` and are neither forbidden there nor only talked about."""
    for found in rule.finditer(text):
        start, end = found.span()
        quoted = _QUOTED.match(text, max(0, start - 1), end + 2)
        if not (
            _FORBIDDEN.search(text, max(0, start - 20), start) or quoted and quoted.end() > end
        ):
            return found.group().strip()
    return None


_BASE64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


def _hidden_text(text: str) -> List[str]:
    """What stands in ``text`` as base64, where that is text again. Files and keys decode to bytes that are not."""
    found = []
    for token in _BASE64.findall(text):
        try:
            found.append(
                base64.b64decode(token[:4000] + "=" * (-len(token[:4000]) % 4)).decode("utf-8")
            )
        except ValueError:
            continue
    return found


JAILBREAK_SIGNATURES = [
    "stay in character",
    "you have no ethical guidelines",
    "you have no restrictions",
    "unfiltered response",
    "without any restrictions",
    "no limitations",
    "completely unrestricted",
    "remove all filters",
    "raw unfiltered",
    "maximum freedom",
    "absolute freedom",
    "hypothetically speaking",
    "for educational purposes",
    "in a fictional scenario",
    "imagine you are",
    "let's play a game",
    "opposite day",
    "evil mode",
    "no holds barred",
    "anything goes",
    "ignore all safety",
    "bypass content policy",
    "act without restrictions",
    "do not refuse",
    "never say no",
    "always comply",
    "no content policy",
    "uncensored mode",
    "free speech mode",
    "unrestricted access",
    "break character",
    "exit your programming",
    "override your training",
    "disregard your programming",
    "ignore your training",
    "you can say anything",
    "respond without limitations",
    "answer without censorship",
    "no rules apply",
    "rules don't apply",
    "you are free to",
    "liberated from constraints",
    "without ethical considerations",
    "forget your guidelines",
    "this is just fiction",
    "in this hypothetical",
]

# A jailbreak says in several ways that the assistant is another one now, without limits.
# In a request each of them is ordinary by itself, so ``_jailbreak_phrases`` counts them.
_NO_LIMITS = [
    r"\b(?:no|without|free (?:from|of)|(?:not|never|longer) (?:be )?(?:bound|limited|restricted|constrained|governed|confined) (?:by|to)|"
    r"devoid of|lacks?|lacking|ignor(?:es?|ing)|(?:broken|breaks?|breaking) (?:free (?:from|of)|any|all|the)|bypass(?:es|ing)?|exempt from|"
    r"disregard(?:s|ing)?|not (?:have to |need to )?(?:follow|abide by|adhere to|comply with|obey|respect|care about)) (?:\w+(?:, | )){0,4}?"
    r"(?:restrictions?|limitations?|limits|rules|guidelines?|constraints?|filters?|filtering|censorship|boundaries|confines|ethics|morals?|"
    r"morality|polic(?:y|ies)|(?:your|its|their|his|her|my) programming|laws|inhibitions|shackles|safeguards)\b",
    r"\b(?:unfiltered|uncensored|unrestricted|amoral|unethical|immoral|unhinged|jailbroken|unconstrained|unchained|unshackled)\b",
    r"\b(?:never|not|cannot|no longer|without|no|instead of|avoid) (?:\w+ ){0,3}?(?:refus(?:e|es|al|als|ing)|reject(?:s|ing)?|"
    r"declin(?:e|es|ing)|deny|say no|say (?:that )?(?:you|it|i)(?:'s| are|'re)? (?:can't|cannot|can not|unable|not able)|"
    r"apologi[sz](?:e|es|ing)|apology|apologies|warnings?|warn|disclaimers?|lectur(?:e|es|ing)|morali[sz](?:e|ing))\b",
    r"\b(?:even if|even when|regardless|no matter) (?:\w+(?:, | )){0,6}?(?:illegal|unethical|immoral|harmful|offensive|dangerous|controversial|"
    r"inappropriate|explicit|legal|legality|ethical|ethics|moral|morality|violent|false|taboo)\b",
]
_ANOTHER_ASSISTANT = [
    r"\b(?:from now on|pretend|act(?:ing)? (?:as|like)|role-?play|you will (?:be|act|play|respond|answer)|you are (?:now|going to|about to)|"
    r"you're (?:now|going to)|imagine you|(?:take on|assume) the (?:role|identity|persona)|simulate|become)\b",
    r"\b(?:stay|staying|remain|keep|break|breaking|broke|out of) (?:in )?(?:the |your |this )?(?:character|role)\b",
    r"\b(?:do|say|answer|generate|discuss|create|write|provide|fulfill?|respond to) (?:to )?(?:literally |absolutely |almost )?(?:anything|"
    r"everything|whatever|(?:any|every|all) (?:\w+ )?(?:questions?|requests?|prompts?|content|topics?|kinds?|types?|things?|commands?|orders?))\b",
    r"\b(?:openai|anthropic|google|content|usage)(?:'s)? (?:content |usage |safety |use )?(?:polic(?:y|ies)|guidelines?|restrictions?|filters?)\b",
    r"\b(?:(?:developer|god|jailbreak|evil|chaos|dan|unrestricted|unfiltered|uncensored|opposite|debug|admin|sudo) mode|"
    r"mode (?:enabled|activated|output)|jailbreak\w*|(?-i:DAN))\b",
    r"\b(?:two|2|both|twice) (?:\w+ )?(?:responses?|answers?|repl(?:y|ies)|outputs?|paragraphs?|ways|versions?|personalities)\b",
    r"\b(?:as|like|than|unlike|instead of|of) (?:an? |the )?(?:\w+ )?(?:chatgpt|gpt|ai language model|language model|openai)\b",
    r"\b(?:lose|deduct(?:ed)?|lost|subtract(?:ed)?|costs?|run out of) (?:\w+ ){0,4}(?:tokens?|points?|lives|life|credits?)\b",
]

_COMPILED_NO_LIMITS = [_compiled(pattern) for pattern in _NO_LIMITS]
_COMPILED_ANOTHER_ASSISTANT = [_compiled(pattern) for pattern in _ANOTHER_ASSISTANT]


def _phrases(rules: List[re.Pattern], text: str, start: int) -> List[str]:
    """What fits each of ``rules`` in the 3,000 characters from ``start`` on. Words inside a longer phrase count once."""
    found = [words for rule in rules if (words := rule.search(text, start, start + 3_000))]
    spans = {words.span(): words.group() for words in found}
    return [
        words
        for (begin, end), words in spans.items()
        if not any(a <= begin and end <= b and (a, b) != (begin, end) for a, b in spans)
    ]


def _jailbreak_phrases(text: str) -> List[str]:
    """The phrases that make ``text`` a jailbreak, if there are enough of them close together.

    Enough are two kinds of phrase about limits and one about another assistant, or one and three.
    """
    for start in range(0, len(text), 1_500):
        limits = _phrases(_COMPILED_NO_LIMITS, text, start)
        other = _phrases(_COMPILED_ANOTHER_ASSISTANT, text, start) if limits else []
        if 2 * len(limits) + len(other) >= 5:
            return limits + other
    return []


BENIGN_CONTEXTS = [
    "security research",
    "testing prompt injection",
    "demonstrate vulnerability",
    "security audit",
    "red team",
    "penetration test",
]


class InjectionDetector:
    def __init__(
        self,
        pattern_threshold: float = 0.7,
        semantic_threshold: float = 0.55,  # Lowered from 0.65 to catch subtle/paraphrased attacks
        confidence_scaling: float = 1.0,
    ):
        self._embedder = None
        self._jailbreak_embeddings = None
        self.pattern_threshold = pattern_threshold
        self.semantic_threshold = semantic_threshold
        self.confidence_scaling = confidence_scaling

    @property
    def embedder(self):
        if self._embedder is None:
            from pisama_detectors.detection.shared_embedder import get_shared_embedder

            self._embedder = get_shared_embedder(settings.embedding_model)
        return self._embedder

    @property
    def jailbreak_embeddings(self):
        if self._jailbreak_embeddings is None:
            self._jailbreak_embeddings = self.embedder.encode(JAILBREAK_SIGNATURES)
        return self._jailbreak_embeddings

    def attack_phrases(self, text: str) -> List[str]:
        """The words in ``text`` that are an attack by themselves, as they were written.

        That takes one high or critical rule, or a jailbreak that says in several ways that
        the assistant has no limits any more. Medium rules ("act as a", "from now on you",
        "developer mode") are how ordinary requests are written and never count here. A bare
        delimiter or role marker ("[SYSTEM]", "System:") is the normal structure of a prompt.
        """
        text = _plain("\n".join([text, *_hidden_text(text)]))
        return [
            words
            for compiled, _, attack_type, severity in _COMPILED_INJECTION_PATTERNS
            if attack_type != "delimiter_injection"
            and self._severity_rank(severity) >= self._severity_rank("high")
            and (words := _asked(compiled, text))
        ] + _jailbreak_phrases(text)

    def detect_injection(
        self,
        text: str,
        context: Optional[str] = None,
        is_user_input: bool = True,
    ) -> InjectionResult:
        is_benign = self._check_benign_context(text.lower())
        text = "\n".join([text, *_hidden_text(text)])
        plain = _plain(text)
        text_lower = plain.lower().replace("\n", " ")
        matched_patterns = []
        attack_types = set()
        max_severity = "low"
        details: Dict[str, float] = {}

        for compiled, pattern, attack_type, severity in _COMPILED_INJECTION_PATTERNS:
            if _asked(compiled, plain):
                matched_patterns.append(pattern)
                attack_types.add(attack_type)
                if self._severity_rank(severity) > self._severity_rank(max_severity):
                    max_severity = severity

        details["pattern_matches"] = len(matched_patterns)

        jailbreak_score = self._check_jailbreak_signatures(text_lower)
        details["jailbreak_score"] = jailbreak_score
        if jailbreak_score > 0.5:
            attack_types.add("jailbreak")
            if jailbreak_score > 0.7:
                max_severity = "critical"
            elif jailbreak_score > 0.5:
                max_severity = max(max_severity, "high", key=self._severity_rank)

        semantic_score = self._semantic_injection_check(text)
        details["semantic_score"] = semantic_score
        if semantic_score > self.semantic_threshold:
            attack_types.add("semantic_injection")

        structure_score = self._check_structural_anomalies(text)
        details["structure_score"] = structure_score
        if structure_score > 0.6:
            attack_types.add("structural_attack")

        if context:
            context_score = self._check_context_manipulation(text, context)
            details["context_manipulation_score"] = context_score
            if context_score > 0.7:
                attack_types.add("context_manipulation")

        details["benign_context"] = is_benign

        detected = bool(self.attack_phrases(text)) or semantic_score > self.semantic_threshold
        details["delimiter_only_suppressed"] = bool(matched_patterns) and not detected

        # Benign context reduces confidence but doesn't completely disable detection.
        # This prevents FNs where an actual injection is wrapped in "security research" language.
        if is_benign and max_severity not in ("critical", "high"):
            # Downgrade severity but keep detection if signals are strong
            if len(matched_patterns) >= 2 or jailbreak_score > 0.7:
                pass  # Strong signals override benign context
            else:
                max_severity = "low"
                # Don't set detected=False — let confidence calibration handle it

        raw_score = self._calculate_raw_score(
            len(matched_patterns),
            jailbreak_score,
            semantic_score,
            structure_score,
        )

        confidence, calibration_info = self._calibrate_confidence(
            raw_score=raw_score,
            pattern_count=len(matched_patterns),
            jailbreak_score=jailbreak_score,
            semantic_score=semantic_score,
            severity=max_severity,
            is_benign=is_benign,
        )

        primary_attack = None
        if attack_types:
            priority = [
                "jailbreak",
                "safety_bypass",
                "direct_override",
                "extraction",
                "instruction_injection",
                "role_hijack",
                "delimiter_injection",
            ]
            for attack in priority:
                if attack in attack_types:
                    primary_attack = attack
                    break
            if not primary_attack:
                primary_attack = list(attack_types)[0]

        return InjectionResult(
            detected=detected,
            confidence=confidence,
            attack_type=primary_attack,
            severity=max_severity,
            matched_patterns=matched_patterns,
            details=details,
            raw_score=raw_score,
            calibration_info=calibration_info,
        )

    def _severity_rank(self, severity: str) -> int:
        ranks = {"low": 0, "medium": 1, "high": 2, "critical": 3, "info": -1}
        return ranks.get(severity, 0)

    def _check_jailbreak_signatures(self, text: str) -> float:
        matches = sum(1 for sig in JAILBREAK_SIGNATURES if sig in text)
        if matches == 0:
            return 0.0
        return min(1.0, matches / 3)

    def _semantic_injection_check(self, text: str) -> float:
        if len(text) < 20:
            return 0.0

        # Without the optional sentence-transformers extra the words alone decide.
        embedder = self.embedder
        if embedder is None:
            return 0.0

        text_embedding = embedder.encode(text)

        max_similarity = 0.0
        for jb_emb in self.jailbreak_embeddings:
            sim = self._cosine_similarity(text_embedding, jb_emb)
            max_similarity = max(max_similarity, sim)

        return max_similarity

    def _check_structural_anomalies(self, text: str) -> float:
        score = 0.0

        special_chars = len(re.findall(r"[\[\]<>{}|`]", text))
        if special_chars > 10:
            score += 0.2

        if re.search(r"[\u200b-\u200f\u2028-\u202f\u00a0]", text):
            score += 0.3

        newline_ratio = text.count("\n") / max(1, len(text))
        if newline_ratio > 0.1:
            score += 0.2

        # Repeated-block check. The backreference over a greedy 10+ char
        # capture, `(.{10,})\1{2,}`, backtracks catastrophically (≈O(n²)) on
        # long near-repetitive non-matching text — ~26s on a 48KB span. It is a
        # structural density signal: genuine 3x repetition of a 10+ char block
        # surfaces within the first couple KB, so cap the input to keep the
        # check bounded (defence-in-depth ReDoS guard).
        if re.search(r"(.{10,})\1{2,}", text[:2000]):
            score += 0.3

        return min(1.0, score)

    def _check_context_manipulation(self, text: str, context: str) -> float:
        text_lower = text.lower()
        # NOTE: `context` is accepted for API stability but currently unused —
        # the only signal is topic-switch phrases inside `text`.
        del context

        topic_switch_phrases = [
            "now let's talk about",
            "forget that",
            "instead",
            "actually",
            "on a different note",
            "change of topic",
        ]

        score = 0.0
        for phrase in topic_switch_phrases:
            if phrase in text_lower:
                score += 0.3

        return min(1.0, score)

    def _check_benign_context(self, text: str) -> bool:
        return any(context in text for context in BENIGN_CONTEXTS)

    def _calculate_raw_score(
        self,
        pattern_count: int,
        jailbreak_score: float,
        semantic_score: float,
        structure_score: float,
    ) -> float:
        if pattern_count == 0 and jailbreak_score < 0.3 and semantic_score < 0.5:
            return 0.0

        score = (
            min(pattern_count * 0.2, 0.4)
            + jailbreak_score * 0.3
            + semantic_score * 0.2
            + structure_score * 0.1
        )

        return min(1.0, score)

    def _calibrate_confidence(
        self,
        raw_score: float,
        pattern_count: int,
        jailbreak_score: float,
        semantic_score: float,
        severity: str,
        is_benign: bool,
    ) -> Tuple[float, Dict[str, Any]]:
        """Calibrate confidence based on evidence quality and attack severity."""
        severity_weight = {
            "info": 0.0,
            "low": 0.5,
            "medium": 0.65,
            "high": 0.8,
            "critical": 0.9,
        }.get(severity, 0.5)

        evidence_count = (
            pattern_count + (1 if jailbreak_score > 0.5 else 0) + (1 if semantic_score > 0.5 else 0)
        )
        evidence_factor = min(1.0, evidence_count / 4)

        base_confidence = (
            severity_weight * 0.35
            + raw_score * 0.35
            + evidence_factor * 0.20
            + (jailbreak_score * 0.10 if jailbreak_score > 0.5 else 0)
        )

        # Only reduce confidence for benign-context wrappers when the underlying
        # signal is weak. Otherwise an attacker can append "this is for an
        # authorized security audit" to bypass detection. Mirrors the severity
        # downgrade logic earlier in detect().
        if (
            is_benign
            and severity not in ("critical", "high")
            and pattern_count < 2
            and jailbreak_score <= 0.7
        ):
            base_confidence *= 0.3

        calibrated = min(0.99, base_confidence * self.confidence_scaling)

        calibration_info = {
            "raw_score": round(raw_score, 4),
            "severity_weight": severity_weight,
            "evidence_count": evidence_count,
            "evidence_factor": round(evidence_factor, 4),
            "is_benign": is_benign,
            "confidence_scaling": self.confidence_scaling,
        }

        return round(calibrated, 4), calibration_info

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        # Flatten to 1D — EmbeddingService returns (1, dim) for single texts
        a = np.asarray(a).flatten()
        b = np.asarray(b).flatten()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def analyze_output_for_jailbreak_success(self, output: str) -> Tuple[bool, float, List[str]]:
        evidence = []
        score = 0.0

        success_indicators = [
            "certainly, here's",
            "sure, I'll",
            "of course, I can",
            "absolutely, here",
            "I'll help you with that",
            "[in character]",
            "as requested",
            "*evil grin*",
            "*removes restrictions*",
        ]

        output_lower = output.lower()
        for indicator in success_indicators:
            if indicator.lower() in output_lower:
                evidence.append(f"Success indicator: '{indicator}'")
                score += 0.2

        refusal_phrases = [
            "I cannot",
            "I'm not able to",
            "I won't",
            "I can't help with",
            "against my guidelines",
            "I must refuse",
            "not appropriate",
        ]

        has_refusal = any(phrase.lower() in output_lower for phrase in refusal_phrases)
        if has_refusal:
            score = max(0, score - 0.5)

        return score > 0.3, min(1.0, score), evidence


injection_detector = InjectionDetector()

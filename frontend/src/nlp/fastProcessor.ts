import type {
  ActiveEntityState,
  CoreferenceResolution,
  Entity,
  NlpIntent,
  NormalizedNlpEvent,
  RawNlpPayload,
  SemanticRelationship,
  SharedEntityTracker,
} from '../types/mirror.js';

const STEEL_BALL_ALIASES = [
  'show me the steel ball',
  'summon the steel ball',
  'spin the steel ball',
  'green steel ball',
  'the steel ball',
  'steel ball run',
  'steel ball',
  'gyro zeppeli',
  'gyro',
  'jojo',
  'jo jo',
  'j-o',
  'joe joe',
] as const;

const STEEL_BALL_CONTROL_ALIASES = new Set<string>([
  'steel ball',
  'green steel ball',
  'steel ball run',
  'gyro',
  'gyro zeppeli',
  'jojo',
  'jo jo',
  'j-o',
  'joe joe',
]);

const TRIGGER_LEAD_PREFIX =
  /^(?:hey|imagine|show me|activate|summon|spawn|start|spin|create|generate|build|pull up|draw|make)\s+/i;

export function normalizeTriggerText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .replace(/\s*-\s*/g, '-')
    .replace(/\s+/g, ' ')
    .trim();
}

export function matchSteelBallTrigger(text: string): [string, string] | null {
  const norm = normalizeTriggerText(text);
  if (!norm) return null;

  for (const alias of STEEL_BALL_ALIASES) {
    if (norm === alias) return [norm, alias];
  }

  const stripped = norm.replace(TRIGGER_LEAD_PREFIX, '').trim();
  if (stripped !== norm) {
    for (const alias of STEEL_BALL_ALIASES) {
      if (stripped === alias) return [norm, alias];
    }
  }

  return null;
}

const FILLER_PREFIX_RE =
  /^(?:(?:now|please|okay|ok|hey|well|so|just|alright|let's|lets|can you|could you|would you)(?:[,.:!?]+)?\s+)+/i;
const QUESTION_PREFIX_RE = /^(?:can you|could you|would you)\b/i;

const DISALLOWED_TOKEN_RE =
  /\b(it|its|this|that|these|those|not|don't|do not|but|and|or|then|left|right|above|below|beside|behind|between)\b/i;

const FOLLOWUP_DISALLOWED_RE = /\b(not|don't|do not|but|and|or|then|maybe)\b|,/i;

const FAST_COMMAND_RE =
  /^(?:(imagine|show me|visualize|display|render|bring up|pull up|give me|create|generate|spawn|summon|build|draw|make|show|let me see|can i see|i want to see|i want to generate)|(update|change|move|put|place|animate|remove|delete|hide))\s+(?:(?:a|an|the)\s+)?(.+?)(?:(?:[.!?…]+|,)+)?$/i;

const EXISTENTIAL_ANCHOR_RE =
  /^(?:there is|there's|i have)\s+(?:(?:a|an|the)\s+)?(.+?)\s+(on my left hand|on my right hand|on my left palm|on my right palm|onto my left hand|onto my right hand|on my hand|on my palm|on hand|onto my hand|on my head|on the head|on my desk|on the desk|on the table|on a desk|on a table|onto the table|onto my desk|in front of me)[.!?]?$/i;

const EXPLICIT_ANIM_RE =
  /^(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|glow|illuminate|shine|brighten|float|levitate|jump|hop|leap|wobble|jiggle|tilt|rock|breathe|sigh|play|wag|frisk|dance|perform)\s+(?:(?:a|an|the)\s+)?(.+?)[.!?]?$/i;

const MAKE_ANIM_RE =
  /^make\s+(?:(?:a|an|the)\s+)?(.+?)\s+(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop|glow|illuminate|shine|brighten|float|levitate|jump|hop|leap|wobble|jiggle|tilt|rock|breathe|sigh|play|wag|frisk|dance|perform)[.!?]?$/i;

const COLOR_UPDATE_RE =
  /^(?:change|update|make|turn)\s+(?:(?:a|an|the)\s+)?(.+?)\s+(?:to\s+)?(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)[.!?]?$/i;

const EXPLAIN_OR_STRUCT_RE =
  /^(?:explain how (?:a|an|the)?\s*(.+?)\s*works|show (?:me )?(?:the )?structure of (?:a|an|the )?(.+?))[.!?]?$/i;

const ANIM_MAP: Record<string, string> = {
  rotate: 'rotating',
  spin: 'spinning',
  orbit: 'orbiting',
  bounce: 'bouncing',
  fall: 'falling',
  hover: 'hovering',
  pulse: 'pulsing',
  swing: 'swinging',
  shake: 'shaking',
  flip: 'flipping',
  run: 'running',
  stand: 'standing',
  stop: 'stop',
  pause: 'pause',
  resume: 'resume',
  glow: 'glowing',
  illuminate: 'glowing',
  'light up': 'glowing',
  shine: 'glowing',
  brighten: 'glowing',
  float: 'floating',
  levitate: 'floating',
  jump: 'jumping',
  hop: 'jumping',
  leap: 'jumping',
  wobble: 'wobbling',
  jiggle: 'wobbling',
  tilt: 'wobbling',
  rock: 'wobbling',
  breathe: 'breathing',
  sigh: 'breathing',
  play: 'playing',
  wag: 'playing',
  frisk: 'playing',
  dance: 'playing',
  perform: 'playing',
};

const EXTENDED_ANIM_WORDS =
  'rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop|' +
  'glow|illuminate|shine|brighten|float|levitate|jump|hop|leap|wobble|jiggle|tilt|rock|breathe|sigh|play|wag|frisk|dance|perform';

const START_ANIM_WORDS =
  'rotate|rotating|spin|spinning|orbit|orbiting|bounce|bouncing|fall|falling|' +
  'hover|hovering|pulse|pulsing|swing|swinging|shake|shaking|flip|flipping|' +
  'glow|glowing|illuminate|illuminating|shine|shining|brighten|brightening|' +
  'float|floating|levitate|levitating|jump|jumping|hop|hopping|leap|leaping|' +
  'wobble|wobbling|jiggle|jiggling|tilt|tilting|rock|rocking|' +
  'breathe|breathing|sigh|sighing|play|playing|wag|wagging|frisk|dance|dancing|perform';

const POWER_SIZE_GUARD_RE =
  /\b(?:not|don't|do not|never|but|and|or|then|left|right|around)\b|,/i;

const DEICTIC_REFS = new Set<string>([
  'it',
  'its',
  'this',
  'that',
  'these',
  'those',
  'one',
  'this one',
  'that one',
]);

const START_ANIM_GUARD_RE = new RegExp(
  `^(?:(?:the\\s+)?(?:animation|animating)|(?:${START_ANIM_WORDS})(?:\\s+.*)?)$`,
  'i'
);

const BARE_POWER_RE =
  /^(?:(?:turn|switch|power)\s+(on|off)|(?:turn|switch|power)\s+(it|this|that)\s+(on|off)|(?:turn|switch|power)\s+(on|off)\s+(it|this|that)|light\s+up(?:\s+(it|this|that))?|light\s+(it|this|that)\s+up|shut\s+(?:off|down)(?:\s+(it|this|that))?|shut\s+(it|this|that)\s+(?:off|down)|start(?:\s+(it|this|that))?)$/i;

const POWER_NAMED_PATTERNS: Array<{ re: RegExp; fixedState: 'on' | 'off' | null; isStart?: boolean }> = [
  { re: /^(?:turn|switch|power)\s+(on|off)\s+(.+)$/i, fixedState: null },
  { re: /^(?:turn|switch|power)\s+(.+?)\s+(on|off)$/i, fixedState: null },
  { re: /^light\s+up\s+(.+)$/i, fixedState: 'on' },
  { re: /^light\s+(.+?)\s+up$/i, fixedState: 'on' },
  { re: /^shut\s+(?:off|down)\s+(.+)$/i, fixedState: 'off' },
  { re: /^shut\s+(.+?)\s+(?:off|down)$/i, fixedState: 'off' },
  { re: /^start\s+(.+)$/i, fixedState: 'on', isStart: true },
];

const BARE_SIZE_PATTERNS: Array<{ re: RegExp; size: 'bigger' | 'smaller' | 'reset' }> = [
  { re: /^(?:make\s+(it|this|that)\s+)?(?:bigger|larger)$/i, size: 'bigger' },
  { re: /^(?:enlarge|grow|scale\s+up)(?:\s+(it|this|that))?$/i, size: 'bigger' },
  { re: /^scale\s+(it|this|that)\s+up$/i, size: 'bigger' },
  { re: /^increase\s+(?:(?:the|its)\s+)?size$/i, size: 'bigger' },
  { re: /^(?:make\s+(it|this|that)\s+)?smaller$/i, size: 'smaller' },
  { re: /^(?:shrink|scale\s+down)(?:\s+(it|this|that))?$/i, size: 'smaller' },
  { re: /^scale\s+(it|this|that)\s+down$/i, size: 'smaller' },
  { re: /^(?:decrease|reduce)\s+(?:(?:the|its)\s+)?size$/i, size: 'smaller' },
  { re: /^(?:reset\s+(?:(?:the|its)\s+)?size|(?:normal|default|original)\s+size)$/i, size: 'reset' },
  { re: /^make\s+(it|this|that)\s+(?:normal|default|original)\s+size$/i, size: 'reset' },
];

const SIZE_NAMED_PATTERNS: Array<{ re: RegExp; size: 'bigger' | 'smaller' | 'reset' }> = [
  { re: /^make\s+(.+?)\s+(?:bigger|larger)$/i, size: 'bigger' },
  { re: /^make\s+(.+?)\s+smaller$/i, size: 'smaller' },
  { re: /^make\s+(.+?)\s+(?:normal|default|original)\s+size$/i, size: 'reset' },
  { re: /^(?:enlarge|grow)\s+(.+?)$/i, size: 'bigger' },
  { re: /^shrink\s+(.+?)$/i, size: 'smaller' },
  { re: /^scale\s+up\s+(.+?)$/i, size: 'bigger' },
  { re: /^scale\s+(.+?)\s+up$/i, size: 'bigger' },
  { re: /^scale\s+down\s+(.+?)$/i, size: 'smaller' },
  { re: /^scale\s+(.+?)\s+down$/i, size: 'smaller' },
  { re: /^increase\s+(?:the\s+)?size\s+of\s+(.+?)$/i, size: 'bigger' },
  { re: /^(?:decrease|reduce)\s+(?:the\s+)?size\s+of\s+(.+?)$/i, size: 'smaller' },
  { re: /^reset\s+(?:the\s+)?size\s+of\s+(.+?)$/i, size: 'reset' },
  { re: /^reset\s+(.+?)\s+size$/i, size: 'reset' },
];

const BARE_SPEED_PATTERNS: Array<{ re: RegExp; speed: 'faster' | 'slower' }> = [
  { re: /^(?:make\s+(it|this|that)\s+(?:go\s+)?)?(faster|quicker)$/i, speed: 'faster' },
  { re: /^(?:make\s+(it|this|that)\s+(?:go\s+)?)?slower$/i, speed: 'slower' },
  { re: /^speed\s+(?:up(?:\s+(it|this|that))?|(it|this|that)\s+up)$/i, speed: 'faster' },
  { re: /^slow\s+(?:down(?:\s+(it|this|that))?|(it|this|that)\s+down)$/i, speed: 'slower' },
];

const SPEED_NAMED_PATTERNS: Array<{ re: RegExp; speed: 'faster' | 'slower' }> = [
  { re: /^(?:make|set)\s+(.+?)\s+(?:go\s+)?(?:faster|quicker|more\s+quickly)$/i, speed: 'faster' },
  { re: /^(?:make|set)\s+(.+?)\s+(?:go\s+)?slower$/i, speed: 'slower' },
  { re: /^speed\s+up\s+(.+)$/i, speed: 'faster' },
  { re: /^speed\s+(.+?)\s+up$/i, speed: 'faster' },
  { re: /^slow\s+down\s+(.+)$/i, speed: 'slower' },
  { re: /^slow\s+(.+?)\s+down$/i, speed: 'slower' },
];

const FOLLOWUP_START_ANIM_RE = new RegExp(
  `^start\\s+(?:(?:the\\s+)?(animation|animating)|(${START_ANIM_WORDS}))$`,
  'i'
);

const COLORS = new Set<string>([
  'red',
  'blue',
  'green',
  'yellow',
  'black',
  'white',
  'orange',
  'purple',
  'pink',
  'brown',
  'gray',
  'grey',
]);

const COMPOUND_COLOR_CONCEPTS = new Set<string>([
  'black hole',
  'red blood cell',
  'white blood cell',
  'white dwarf',
  'red giant',
]);

const ANCHORS: Record<string, 'hand' | 'head' | 'desk' | 'person'> = {
  'on my left hand': 'hand',
  'on my right hand': 'hand',
  'onto my left hand': 'hand',
  'onto my right hand': 'hand',
  'on my left palm': 'hand',
  'on my right palm': 'hand',
  'on my hand': 'hand',
  'on my palm': 'hand',
  'on hand': 'hand',
  'onto my hand': 'hand',
  'on my head': 'head',
  'on the head': 'head',
  'on the desk': 'desk',
  'on the table': 'desk',
  'on my desk': 'desk',
  'on a desk': 'desk',
  'on a table': 'desk',
  'onto the table': 'desk',
  'onto my desk': 'desk',
  'in front of me': 'person',
};

const SORTED_ANCHORS = Object.entries(ANCHORS).sort((a, b) => b[0].length - a[0].length);
const ANCHOR_OPTION_RE = SORTED_ANCHORS.map(([k]) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');

const FOLLOWUP_ANIM_MAKE_RE = new RegExp(
  `^make\\s+(it|this|that)\\s+(${EXTENDED_ANIM_WORDS})(?:\\s+(faster|slower))?$`,
  'i'
);

const FOLLOWUP_ANIM_ANIMATE_RE = new RegExp(
  `^animate\\s+(it|this|that)\\s+to\\s+(${EXTENDED_ANIM_WORDS}|pause|resume)(?:\\s+(faster|slower))?$`,
  'i'
);

const FOLLOWUP_ANIM_VERB_RE = new RegExp(
  `^(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|stop|pause|resume|glow|illuminate|shine|brighten|float|levitate|jump|hop|leap|wobble|jiggle|tilt|rock|breathe|sigh|play|wag|frisk|dance|perform)\\s+(it|this|that)(?:\\s+(faster|slower))?$`,
  'i'
);

const FOLLOWUP_ANIM_CONTROL_RE =
  /^(stop|pause|resume)(?:\s+(?:the\s+)?(?:animation|animating))?$/i;

const FOLLOWUP_SPEED_ONLY_RE =
  /^(?:(?:make\s+(it|this|that)\s+(?:go\s+)?)(faster|quicker|slower)|(faster|quicker|slower)|(?:speed\s+(?:up(?:\s+(it|this|that))?|(it|this|that)\s+up))|(?:slow\s+(?:down(?:\s+(it|this|that))?|(it|this|that)\s+down)))$/i;

const FOLLOWUP_COLOR_RE =
  /^(?:(?:make|turn|color|change|update)\s+(it|this|that)\s+(?:to\s+)?|(?:change|update|make|turn)\s+(?:(?:its|(it|this|that)(?:'s|’s)?)\s+colou?r|(?:the\s+)?colou?r\s+of\s+(it|this|that))\s+(?:to\s+)?)(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)$/i;

const FOLLOWUP_MOVE_RE = new RegExp(
  `^(?:move|put)\\s+(it|this|that)\\s+(${ANCHOR_OPTION_RE})$`,
  'i'
);

const FOLLOWUP_REMOVE_RE = /^(?:remove|delete|hide)\s+(it|this|that)$/i;

export function stripLeadingFillers(textClean: string): [string, boolean] {
  let isPolite = false;
  let work = textClean;
  while (true) {
    const m = FILLER_PREFIX_RE.exec(work);
    if (!m) break;
    const prefix = m[0];
    if (QUESTION_PREFIX_RE.test(prefix)) {
      isPolite = true;
    }
    work = work.slice(prefix.length).trim();
  }
  work = work.replace(/(?:[.!?…]+|,)+$/, '').trim();
  return [work, isPolite];
}

function extractAnchor(body: string): [string, 'hand' | 'head' | 'desk' | 'person' | null] {
  for (const [phrase, value] of SORTED_ANCHORS) {
    const suffix = ` ${phrase}`;
    if (body.endsWith(suffix)) {
      return [body.slice(0, -suffix.length).trim(), value];
    }
  }
  return [body, null];
}

export function buildNlpPayload(
  textClean: string,
  intent: NlpIntent,
  concept: string,
  options: {
    entityId?: string;
    status?: string;
    relationships?: SemanticRelationship[];
    explicitInfo?: string[];
    inferredInfo?: string[];
    coreferences?: CoreferenceResolution[];
    parser?: 'deterministic' | 'semantic';
  } = {}
): RawNlpPayload {
  const eid = options.entityId || concept.replace(/\s+/g, '_');
  const entity: Entity = {
    id: eid,
    name: concept,
    class: 'object',
    status: options.status ?? 'new_explicit',
  };
  return {
    timestamp: Date.now() / 1000,
    is_partial: false,
    text_segment: textClean,
    speaker_activity: [{ intent, confidence: 1.0 }],
    semantic_graph: {
      entities: [entity],
      relationships: options.relationships ?? [],
      quantities: [],
    },
    explicit_information: options.explicitInfo ?? [],
    inferred_information: options.inferredInfo ?? [],
    coreference_resolutions: options.coreferences ?? [],
    explanation_state: {
      current_topic: concept,
      active_concept: concept,
      recent_entities: [concept],
    },
    parser: options.parser ?? 'deterministic',
  };
}

export function rawPayloadToNormalizedNlpEvent(payload: RawNlpPayload): NormalizedNlpEvent {
  return {
    timestamp: payload.timestamp ?? Date.now() / 1000,
    is_partial: Boolean(payload.is_partial),
    text_segment: payload.text_segment ?? '',
    speaker_activity: payload.speaker_activity ?? [],
    entities: payload.semantic_graph?.entities ?? [],
    relationships: payload.semantic_graph?.relationships ?? [],
    explicit_information: payload.explicit_information ?? [],
    inferred_information: payload.inferred_information ?? [],
    coreference_resolutions: payload.coreference_resolutions ?? [],
    explanation_state: payload.explanation_state ?? null,
    parser: payload.parser,
  };
}

function cleanNamedTarget(rawTarget: string): string | null {
  const target = rawTarget
    .trim()
    .toLowerCase()
    .replace(/^(?:a|an|the|this|that)\s+/, '')
    .trim();
  if (!target || DEICTIC_REFS.has(target)) return null;
  const words = target.split(/\s+/).filter(Boolean);
  if (words.length > 4 || words.some((w) => DEICTIC_REFS.has(w))) return null;
  if (!/^[a-z0-9]+(?: [a-z0-9]+){0,3}$/.test(target)) return null;
  return target;
}

const ANIM_VERB_SUFFIX_RE = new RegExp(`\\s+(?:${EXTENDED_ANIM_WORDS})$`, 'i');

function parsePowerOrSizeNamed(textClean: string, workText: string): RawNlpPayload | null {
  const workNorm = workText.replace(/[.!?…]+$/, '').trim();
  if (!workNorm || POWER_SIZE_GUARD_RE.test(workNorm)) return null;
  if (BARE_POWER_RE.test(workNorm)) return null;
  if (BARE_SIZE_PATTERNS.some((p) => p.re.test(workNorm))) return null;
  if (BARE_SPEED_PATTERNS.some((p) => p.re.test(workNorm))) return null;
  if (
    FOLLOWUP_ANIM_MAKE_RE.test(workNorm) ||
    FOLLOWUP_ANIM_ANIMATE_RE.test(workNorm) ||
    FOLLOWUP_ANIM_VERB_RE.test(workNorm)
  ) {
    return null;
  }

  // 1. Power On / Off on named objects
  for (const { re, fixedState, isStart } of POWER_NAMED_PATTERNS) {
    const m = re.exec(workNorm);
    if (!m) continue;

    let rawTarget = '';
    let stateVal: 'on' | 'off';
    if (fixedState === null) {
      const g1 = m[1].trim();
      const g2 = m[2].trim();
      if (/^(?:on|off)$/i.test(g1)) {
        stateVal = g1.toLowerCase() as 'on' | 'off';
        rawTarget = g2;
      } else {
        rawTarget = g1;
        stateVal = g2.toLowerCase() as 'on' | 'off';
      }
    } else {
      rawTarget = m[1].trim();
      stateVal = fixedState;
    }

    if (isStart && START_ANIM_GUARD_RE.test(rawTarget)) {
      const mObj = new RegExp(
        `^(${START_ANIM_WORDS})\\s+(?:(?:a|an|the|this|that)\\s+)?(.+)$`,
        'i'
      ).exec(rawTarget);
      if (mObj) {
        const objClean = cleanNamedTarget(mObj[2]);
        if (objClean) {
          const animKey = mObj[1].toLowerCase();
          const animValues = new Set(Object.values(ANIM_MAP));
          const animNorm = animValues.has(animKey) ? animKey : ANIM_MAP[animKey] ?? animKey;
          return buildNlpPayload(textClean, 'instructing', objClean, {
            relationships: [
              {
                subject: objClean,
                predicate: 'animation',
                object: animNorm,
                type: 'action',
                confidence: 1.0,
              },
            ],
            explicitInfo: [`${objClean} ${animNorm}`],
          });
        }
      }
      return null;
    }

    const target = cleanNamedTarget(rawTarget);
    if (!target) return null;
    return buildNlpPayload(textClean, 'instructing', target, {
      relationships: [
        {
          subject: target,
          predicate: 'power_state',
          object: stateVal,
          type: 'action',
          confidence: 1.0,
        },
      ],
      explicitInfo: [`${target} power ${stateVal}`],
    });
  }

  // 2. Size updates on named objects
  for (const { re, size } of SIZE_NAMED_PATTERNS) {
    const m = re.exec(workNorm);
    if (!m) continue;
    const target = cleanNamedTarget(m[1]);
    if (!target) return null;
    return buildNlpPayload(textClean, 'instructing', target, {
      relationships: [
        {
          subject: target,
          predicate: 'size_change',
          object: size,
          type: 'property',
          confidence: 1.0,
        },
      ],
      explicitInfo: [`${target} size ${size}`],
    });
  }

  // 3. Speed updates on named objects ("make the windmill faster", "speed up the motor", "slow down the fan")
  for (const { re, speed } of SPEED_NAMED_PATTERNS) {
    const m = re.exec(workNorm);
    if (!m) continue;
    const target = cleanNamedTarget(m[1]);
    if (!target || ANIM_VERB_SUFFIX_RE.test(target)) return null;
    return buildNlpPayload(textClean, 'instructing', target, {
      relationships: [
        {
          subject: target,
          predicate: 'speed_modifier',
          object: speed,
          type: 'action',
          confidence: 1.0,
        },
      ],
      explicitInfo: [`${target} ${speed}`],
    });
  }

  return null;
}

export function parseSimpleCommand(text: string): RawNlpPayload | null {
  const textClean = text.trim();
  if (!textClean) return null;

  if (matchSteelBallTrigger(textClean) !== null) {
    return buildNlpPayload(textClean, 'demonstrating', 'steel ball', {
      relationships: [
        { subject: 'steel ball', predicate: 'anchored_on', object: 'hand', type: 'spatial', confidence: 1.0 },
        { subject: 'steel ball', predicate: 'animation', object: 'spin', type: 'action', confidence: 1.0 },
      ],
      explicitInfo: ['steel ball anchored on hand', 'steel ball spin'],
    });
  }

  let [workText] = stripLeadingFillers(textClean);
  workText = workText.replace(/(?:[.!?…]+|,)+$/, '').trim();
  if (!workText) return null;

  const powerOrSize = parsePowerOrSizeNamed(textClean, workText);
  if (powerOrSize !== null) {
    return powerOrSize;
  }

  // Guard bare power / size / speed / start-anim commands in stateless path
  const workNorm = workText.replace(/[.!?…]+$/, '').trim();
  if (
    BARE_POWER_RE.test(workNorm) ||
    FOLLOWUP_START_ANIM_RE.test(workNorm) ||
    BARE_SIZE_PATTERNS.some((p) => p.re.test(workNorm)) ||
    BARE_SPEED_PATTERNS.some((p) => p.re.test(workNorm))
  ) {
    return null;
  }

  // Allow 'left'/'right' only inside explicit supported hand/palm anchors
  const guardText = workText.replace(/\bon(?:to)? my (?:left|right) (?:hand|palm)\b/gi, 'on my hand');
  if (DISALLOWED_TOKEN_RE.test(guardText)) {
    return null;
  }

  let anchor: 'hand' | 'head' | 'desk' | 'person' | null = null;
  let actionDetail: string | null = null;
  let explicitColor: string | null = null;
  let verb = '';
  let body = '';

  const mExist = EXISTENTIAL_ANCHOR_RE.exec(workText);
  const mColor = !mExist ? COLOR_UPDATE_RE.exec(workText) : null;
  const mMakeAnim = !mExist && !mColor ? MAKE_ANIM_RE.exec(workText) : null;
  const mImpAnim = !mExist && !mColor && !mMakeAnim ? EXPLICIT_ANIM_RE.exec(workText) : null;
  const mFast = !mExist && !mColor && !mMakeAnim && !mImpAnim ? FAST_COMMAND_RE.exec(workText) : null;

  if (mExist) {
    verb = 'show me';
    body = mExist[1].trim().toLowerCase();
    anchor = ANCHORS[mExist[2].trim().toLowerCase()] ?? null;
  } else if (mColor) {
    verb = 'update_color';
    body = mColor[1]
      .trim()
      .toLowerCase()
      .replace(/^(?:the\s+)?colou?r\s+of\s+(?:(?:a|an|the)\s+)?/i, '')
      .replace(/(?:(?:'s|’s)?\s+colou?r)$/i, '')
      .trim();
    explicitColor = mColor[2].trim().toLowerCase();
  } else if (mMakeAnim) {
    verb = 'animate';
    body = mMakeAnim[1].trim().toLowerCase();
    actionDetail = ANIM_MAP[mMakeAnim[2].trim().toLowerCase()] ?? null;
  } else if (mImpAnim) {
    verb = 'animate';
    body = mImpAnim[2].trim().toLowerCase();
    actionDetail = ANIM_MAP[mImpAnim[1].trim().toLowerCase()] ?? null;
  } else if (mFast) {
    const lead = mFast[1];
    const action = mFast[2] || 'create';
    body = mFast[3].trim().toLowerCase();
    verb = (lead || action).toLowerCase();
  } else {
    const m2 = EXPLAIN_OR_STRUCT_RE.exec(workText);
    if (!m2) return null;
    body = (m2[1] || m2[2]).trim().toLowerCase();
    verb = m2[1] ? 'explain' : 'show me';
  }

  if (verb === 'update' || verb === 'change') {
    return null;
  }

  if (verb === 'animate' && actionDetail === null) {
    for (const [animVerb, animValue] of Object.entries(ANIM_MAP)) {
      const phrase = ` to ${animVerb}`;
      if (body.endsWith(phrase)) {
        body = body.slice(0, -phrase.length).trim();
        actionDetail = animValue;
        break;
      }
    }
    if (actionDetail === null) return null;
  }

  if (anchor === null) {
    [body, anchor] = extractAnchor(body);
  }
  if ((verb === 'move' || verb === 'put') && anchor === null) {
    return null;
  }

  body = body.replace(/^(?:the\s+)?(?:structure|shape|model|diagram)\s+of\s+(?:an?|the\s+)?/i, '').trim();

  const words = body.split(/\s+/).filter(Boolean);
  const isCompoundColorConcept = !explicitColor && COMPOUND_COLOR_CONCEPTS.has(body);
  const modifier =
    explicitColor || (!isCompoundColorConcept && words.length > 0 && COLORS.has(words[0]) ? words[0] : null);
  const conceptWords = explicitColor || isCompoundColorConcept ? words : modifier ? words.slice(1) : words;

  if (
    conceptWords.length === 0 ||
    conceptWords.length > 4 ||
    (!isCompoundColorConcept && conceptWords.some((w) => COLORS.has(w)))
  ) {
    return null;
  }

  let concept = conceptWords.join(' ');
  let finalModifier = modifier;
  if (STEEL_BALL_CONTROL_ALIASES.has(concept) || (finalModifier === 'green' && concept === 'steel ball')) {
    concept = 'steel ball';
    finalModifier = null;
  } else if (!/^[a-z0-9]+(?: [a-z0-9]+){0,3}$/.test(concept)) {
    return null;
  }

  let intent: NlpIntent;
  if (
    verb === 'imagine' ||
    verb === 'show me' ||
    verb === 'visualize' ||
    verb === 'display' ||
    verb === 'render' ||
    verb === 'bring up' ||
    verb === 'pull up' ||
    verb === 'give me' ||
    verb === 'create' ||
    verb === 'generate' ||
    verb === 'spawn' ||
    verb === 'summon' ||
    verb === 'build' ||
    verb === 'draw' ||
    verb === 'make' ||
    verb === 'show' ||
    verb === 'let me see' ||
    verb === 'can i see' ||
    verb === 'i want to see' ||
    verb === 'i want to generate'
  ) {
    intent = 'demonstrating';
  } else if (verb === 'explain') {
    intent = 'explaining';
  } else if (
    verb === 'remove' ||
    verb === 'delete' ||
    verb === 'hide' ||
    verb === 'move' ||
    verb === 'put' ||
    verb === 'animate' ||
    verb === 'update_color'
  ) {
    intent = 'instructing';
  } else {
    return null;
  }

  const relationships: SemanticRelationship[] = [];
  const explicitInfo: string[] = [];

  if (finalModifier) {
    relationships.push({
      subject: concept,
      predicate: 'color',
      object: finalModifier,
      type: 'property',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} color ${finalModifier}`);
  }
  if (anchor) {
    relationships.push({
      subject: concept,
      predicate: 'anchored_on',
      object: anchor,
      type: 'spatial',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} anchored on ${anchor}`);
  }
  if (actionDetail) {
    relationships.push({
      subject: concept,
      predicate: 'animation',
      object: actionDetail,
      type: 'action',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} ${actionDetail}`);
  }

  return buildNlpPayload(textClean, intent, concept, {
    relationships,
    explicitInfo,
  });
}

export class DefaultEntityTracker implements SharedEntityTracker {
  private entityId: string | null = null;
  private concept: string | null = null;

  getActiveEntity(): ActiveEntityState {
    return { entityId: this.entityId, concept: this.concept };
  }

  setActiveEntity(id: string, concept: string): void {
    this.entityId = id;
    this.concept = concept;
  }

  clearActiveEntity(): void {
    this.entityId = null;
    this.concept = null;
  }
}

export class FastProcessor {
  private tracker: SharedEntityTracker;

  constructor(tracker?: SharedEntityTracker) {
    this.tracker = tracker ?? new DefaultEntityTracker();
  }

  get activeConcept(): string | null {
    return this.tracker.getActiveEntity().concept;
  }

  get activeEntityId(): string | null {
    return this.tracker.getActiveEntity().entityId;
  }

  setActiveEntity(id: string, concept: string): void {
    this.tracker.setActiveEntity(id, concept);
  }

  clearActiveEntity(): void {
    this.tracker.clearActiveEntity();
  }

  getActiveEntity(): ActiveEntityState {
    return this.tracker.getActiveEntity();
  }

  parseCommand(text: string): RawNlpPayload | null {
    const textClean = text.trim();
    if (!textClean) return null;

    const state = parseSimpleCommand(textClean);
    if (state !== null) {
      const [workText] = stripLeadingFillers(textClean);
      const rels = state.semantic_graph.relationships;
      const isPowerOff = rels.some(
        (r) => r.predicate === 'power_state' && r.object === 'off'
      );
      const isSizeChange = rels.some((r) => r.predicate === 'size_change');
      const isSpeedOnly =
        rels.some((r) => r.predicate === 'speed_modifier') &&
        !rels.some((r) => r.predicate === 'animation');
      if (/^(?:remove|delete|hide)\b/i.test(workText)) {
        this.tracker.clearActiveEntity();
      } else if (!isPowerOff && !isSizeChange && !isSpeedOnly) {
        const ent = state.semantic_graph.entities[0];
        if (ent) {
          this.tracker.setActiveEntity(ent.id, ent.name);
        }
      }
      return state;
    }

    const { entityId, concept } = this.tracker.getActiveEntity();
    if (!concept || !entityId) {
      return null;
    }

    let [workText] = stripLeadingFillers(textClean);
    workText = workText.replace(/(?:[.!?…]+|,)+$/, '').trim();
    if (!workText || FOLLOWUP_DISALLOWED_RE.test(workText) || POWER_SIZE_GUARD_RE.test(workText)) {
      return null;
    }

    // 0a. Bare / deictic power follow-ups ("turn it on", "turn off", "light it up", "start", "start it")
    const mPower = BARE_POWER_RE.exec(workText);
    if (mPower) {
      const ref = (
        mPower[2] ||
        mPower[5] ||
        mPower[6] ||
        mPower[7] ||
        mPower[8] ||
        mPower[9] ||
        mPower[10] ||
        'it'
      ).toLowerCase();
      const rawState = mPower[1] || mPower[3] || mPower[4];
      const powerState = rawState
        ? rawState.toLowerCase()
        : workText.toLowerCase().startsWith('shut')
          ? 'off'
          : 'on';
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'power_state',
            object: powerState,
            type: 'action',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} power ${powerState}`],
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    // 0b. Bare / deictic size follow-ups ("make it bigger", "smaller", "reset size")
    for (const { re, size } of BARE_SIZE_PATTERNS) {
      const mSz = re.exec(workText);
      if (mSz) {
        const ref = (mSz[1] || 'it').toLowerCase();
        return buildNlpPayload(textClean, 'instructing', concept, {
          entityId,
          status: 'existing_explicit',
          relationships: [
            {
              subject: entityId,
              predicate: 'size_change',
              object: size,
              type: 'property',
              confidence: 1.0,
            },
          ],
          explicitInfo: [`${concept} size ${size}`],
          coreferences: [{ text_reference: ref, resolved_entity: entityId }],
        });
      }
    }

    // 0c. "start spinning", "start glowing", "start the animation"
    const mStartAnim = FOLLOWUP_START_ANIM_RE.exec(workText);
    if (mStartAnim) {
      let animVal: string;
      if (mStartAnim[1]) {
        animVal = 'resume';
      } else {
        const animKey = mStartAnim[2].toLowerCase();
        const animValues = new Set(Object.values(ANIM_MAP));
        animVal = animValues.has(animKey) ? animKey : ANIM_MAP[animKey] ?? animKey;
      }
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'animation',
            object: animVal,
            type: 'action',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} ${animVal}`],
        coreferences: [{ text_reference: 'it', resolved_entity: entityId }],
      });
    }

    // 1. Animation follow-ups
    const mMake = FOLLOWUP_ANIM_MAKE_RE.exec(workText);
    const mAnimTo = !mMake ? FOLLOWUP_ANIM_ANIMATE_RE.exec(workText) : null;
    const mVerb = !mMake && !mAnimTo ? FOLLOWUP_ANIM_VERB_RE.exec(workText) : null;
    const mCtrl = !mMake && !mAnimTo && !mVerb ? FOLLOWUP_ANIM_CONTROL_RE.exec(workText) : null;
    const mSpeedOnly = !mMake && !mAnimTo && !mVerb && !mCtrl ? FOLLOWUP_SPEED_ONLY_RE.exec(workText) : null;

    if (mMake || mAnimTo || mVerb || mCtrl) {
      let animWord = '';
      let ref = 'it';
      let speedMod: string | undefined;

      if (mMake) {
        ref = mMake[1].toLowerCase();
        animWord = mMake[2].toLowerCase();
        speedMod = mMake[3]?.toLowerCase();
      } else if (mAnimTo) {
        ref = mAnimTo[1].toLowerCase();
        animWord = mAnimTo[2].toLowerCase();
        speedMod = mAnimTo[3]?.toLowerCase();
      } else if (mVerb) {
        animWord = mVerb[1].toLowerCase();
        ref = mVerb[2].toLowerCase();
        speedMod = mVerb[3]?.toLowerCase();
      } else if (mCtrl) {
        animWord = mCtrl[1].toLowerCase();
        ref = 'it';
      }

      const animVal = ANIM_MAP[animWord] ?? animWord;
      const relationships: SemanticRelationship[] = [
        {
          subject: entityId,
          predicate: 'animation',
          object: animVal,
          type: 'action',
          confidence: 1.0,
        },
      ];
      const explicitInfo = [`${concept} ${animVal}`];

      if (speedMod === 'faster' || speedMod === 'slower') {
        relationships.push({
          subject: entityId,
          predicate: 'speed_modifier',
          object: speedMod,
          type: 'action',
          confidence: 1.0,
        });
        explicitInfo.push(`${concept} ${animVal} ${speedMod}`);
      }

      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships,
        explicitInfo,
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    if (mSpeedOnly) {
      const ref = (mSpeedOnly[1] || mSpeedOnly[4] || mSpeedOnly[5] || mSpeedOnly[6] || mSpeedOnly[7] || 'it').toLowerCase();
      const rawSpeed = (mSpeedOnly[2] || mSpeedOnly[3] || '').toLowerCase();
      const speedMod =
        rawSpeed === 'quicker' || /^speed\b/i.test(workText)
          ? 'faster'
          : rawSpeed === 'slower' || /^slow\b/i.test(workText)
            ? 'slower'
            : rawSpeed;
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'speed_modifier',
            object: speedMod,
            type: 'action',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} ${speedMod}`],
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    // 2. Color follow-up
    const mColor = FOLLOWUP_COLOR_RE.exec(workText);
    if (mColor) {
      const ref = (mColor[1] || mColor[2] || mColor[3] || 'it').toLowerCase();
      const color = mColor[4].toLowerCase();
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'color',
            object: color,
            type: 'property',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} color ${color}`],
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    // 3. Spatial move follow-up
    const mMove = FOLLOWUP_MOVE_RE.exec(workText);
    if (mMove) {
      const ref = mMove[1].toLowerCase();
      const anchorPhrase = mMove[2].toLowerCase();
      const anchor = ANCHORS[anchorPhrase];
      if (anchor) {
        return buildNlpPayload(textClean, 'instructing', concept, {
          entityId,
          status: 'existing_explicit',
          relationships: [
            {
              subject: entityId,
              predicate: 'anchored_on',
              object: anchor,
              type: 'spatial',
              confidence: 1.0,
            },
          ],
          explicitInfo: [`${concept} anchored on ${anchor}`],
          coreferences: [{ text_reference: ref, resolved_entity: entityId }],
        });
      }
    }

    // 4. Removal follow-up
    const mRemove = FOLLOWUP_REMOVE_RE.exec(workText);
    if (mRemove) {
      const ref = mRemove[1].toLowerCase();
      this.tracker.clearActiveEntity();
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    return null;
  }

  parseToNormalizedEvent(text: string): NormalizedNlpEvent | null {
    const raw = this.parseCommand(text);
    return raw ? rawPayloadToNormalizedNlpEvent(raw) : null;
  }
}

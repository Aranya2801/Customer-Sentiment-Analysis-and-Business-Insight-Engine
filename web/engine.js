// Browser port of csa/text.py, the TF-IDF + LR model and csa/insights.py
// aspect extraction. Fed by model.json from scripts/export_web_model.py.
// Works as a plain <script> (window.CSA) and as a CommonJS module (tests).
(function (root) {
  "use strict";

  // ---- csa/text.py
  const WS = /\s+/g;
  const SENT = /(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])|\n+/;
  const CONTRAST = "(?:but|however|though|although|except|yet|whereas)";
  const CLAUSE = new RegExp("\\s*(?:,?\\s+\\b" + CONTRAST + "\\b|;)\\s*", "i");
  const LEADING = new RegExp("^" + CONTRAST + "\\b,?\\s*", "i");

  function normalize(text) {
    return String(text)
      .replace(/[\u2019\u2018]/g, "'")
      .replace(/[\u201c\u201d]/g, '"')
      .replace(WS, " ")
      .trim();
  }

  function sentences(text) {
    return normalize(text).split(SENT).map((p) => (p || "").trim()).filter((p) => p.length > 1);
  }

  function stripChars(s, chars) {
    let a = 0, b = s.length;
    while (a < b && chars.includes(s[a])) a++;
    while (b > a && chars.includes(s[b - 1])) b--;
    return s.slice(a, b);
  }

  function clauses(sentence) {
    return sentence.split(CLAUSE).map((p) => stripChars(p.trim(), " ,").replace(LEADING, "")).filter(Boolean);
  }

  // ---- sklearn TfidfVectorizer, token_pattern (?u)\b\w[\w']*\b, ngram (1, 2)
  // Python's \w is Unicode-aware; JS needs the explicit classes.
  const TOKEN = /[\p{L}\p{N}\p{M}_][\p{L}\p{N}\p{M}_']*/gu;

  function tokens(text) {
    const out = [];
    for (const m of text.toLowerCase().matchAll(TOKEN)) {
      const t = m[0].replace(/'+$/, "");
      if (t) out.push(t);
    }
    return out;
  }

  function ngrams(toks) {
    const out = toks.slice();
    for (let i = 0; i + 1 < toks.length; i++) out.push(toks[i] + " " + toks[i + 1]);
    return out;
  }

  // Python's \b is Unicode-aware too, so build word boundaries by hand for the
  // aspect regexes instead of relying on JS \b (ASCII only).
  // \b is "word char on exactly one side", so "\b\$\d+" needs a letter right
  // before the "$", same as in Python.
  const W = "[\\p{L}\\p{N}\\p{M}_]";
  const WB = "(?:(?<=" + W + ")(?!" + W + ")|(?<!" + W + ")(?=" + W + "))";

  function compileLexicon(lex) {
    const out = {};
    for (const [k, pats] of Object.entries(lex)) {
      out[k] = new RegExp(WB + "(?:" + pats.join("|") + ")" + WB, "iu");
    }
    return out;
  }

  class Model {
    constructor(m) {
      this.classes = m.classes;
      this.idf = Float64Array.from(m.idf);
      this.coef = m.coef.map((r) => Float64Array.from(r));
      this.intercept = m.intercept;
      this.negT = m.neg_threshold;
      this.vocab = new Map();
      m.terms.forEach((t, i) => this.vocab.set(t, i));
      this.aspectNames = Object.keys(m.aspects);
      this.aspectPats = compileLexicon(m.aspects);
    }

    // sparse TF-IDF row: Map(index -> weight), L2-normalised
    features(text) {
      const counts = new Map();
      for (const g of ngrams(tokens(normalize(text)))) {
        const j = this.vocab.get(g);
        if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
      }
      let norm = 0;
      const row = new Map();
      for (const [j, c] of counts) {
        const w = (1 + Math.log(c)) * this.idf[j];
        row.set(j, w);
        norm += w * w;
      }
      norm = Math.sqrt(norm);
      if (norm > 0) for (const [j, w] of row) row.set(j, w / norm);
      return row;
    }

    proba(text) {
      const row = this.features(text);
      const z = this.coef.map((c, k) => {
        let s = this.intercept[k];
        for (const [j, w] of row) s += w * c[j];
        return s;
      });
      const mx = Math.max(...z);
      const e = z.map((v) => Math.exp(v - mx));
      const sum = e.reduce((a, b) => a + b, 0);
      const p = {};
      this.classes.forEach((c, k) => (p[c] = e[k] / sum));
      return p;
    }

    predict(text) {
      const probs = this.proba(text);
      let label = this.classes[0];
      for (const c of this.classes) if (probs[c] > probs[label]) label = c;
      return { label, probs };
    }

    // top n-grams pushing this text toward a class, for the "why" view
    contributions(text, cls, k = 6) {
      const row = this.features(text);
      const ci = this.classes.indexOf(cls);
      const terms = [];
      for (const [j, w] of row) {
        // effect relative to the mean of the other classes, like a log-odds share
        let others = 0;
        this.coef.forEach((c, kk) => { if (kk !== ci) others += c[j]; });
        others /= this.coef.length - 1;
        terms.push({ j, v: w * (this.coef[ci][j] - others) });
      }
      const inv = [];
      for (const [t, i] of this.vocab) if (row.has(i)) inv[i] = t;
      terms.sort((a, b) => b.v - a.v);
      return terms.filter((t) => t.v > 0).slice(0, k).map((t) => ({ term: inv[t.j], weight: t.v }));
    }

    aspectClauses(text) {
      const out = [];
      for (const s of sentences(text)) {
        for (const c of clauses(s)) {
          for (const a of this.aspectNames) if (this.aspectPats[a].test(c)) out.push([a, c]);
        }
      }
      return out;
    }

    aspects(text) {
      return this.aspectClauses(text).map(([aspect, clause]) => {
        const p = this.proba(clause);
        const score = p.positive - p.negative;
        const polarity = score <= -this.negT ? "negative" : score >= this.negT ? "positive" : "neutral";
        return { aspect, clause, score: Math.round(score * 1000) / 1000, polarity };
      });
    }

    analyze(text) {
      const res = this.predict(text);
      res.aspects = this.aspects(text);
      return res;
    }
  }

  const api = { normalize, sentences, clauses, tokens, Model };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CSA = api;
})(typeof self !== "undefined" ? self : this);

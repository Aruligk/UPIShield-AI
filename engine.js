/* UPIShield AI - in-browser inference engine.
   Mirrors upishield_common.py (features + rules + decision) and the trained sklearn models. */
(function (root) {
  var TYPES = ["P2P", "P2M", "QR", "BILL", "COLLECT"];
  var CATS = ["merchant", "individual", "utility", "unknown_vpa"];
  var WORDS = ["refund", "cashback", "kyc", "lottery", "prize", "otp", "urgent", "reward", "verify", "pin", "customer care"];
  var CHALLENGE_AT = 0.35, BLOCK_AT = 0.70;

  function clip(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }

  /* STEP 3 (feature extraction) in JavaScript */
  function extractFeatures(t) {
    var a = t.amount, f = {};
    f.amount = a;
    f.log_amount = Math.log1p(a);
    f.amount_to_avg_ratio = Math.min(50, a / t.sender_avg_amount);
    f.amount_to_balance_ratio = Math.min(1, a / t.balance_before);
    f.is_round_amount = (a % 100 === 0) ? 1 : 0;
    f.near_limit_amount = ((a >= 9500 && a < 10000) || (a >= 49000 && a < 50000) || (a >= 95000 && a < 100000)) ? 1 : 0;
    f.hour = t.hour;
    f.is_night = t.hour < 6 ? 1 : 0;
    f.is_weekend = t.dow >= 5 ? 1 : 0;           /* Mon=0 ... Sun=6 */
    f.account_age_days = t.account_age_days;
    f.is_new_account = t.account_age_days < 30 ? 1 : 0;
    f.txns_last_1h = t.txns_last_1h;
    f.txns_last_24h = t.txns_last_24h;
    f.velocity_ratio = t.txns_last_1h / (t.txns_last_24h + 1);
    f.receiver_complaints = t.receiver_complaints;
    var r = String(t.remark || "").toLowerCase();
    f.suspicious_remark = WORDS.some(function (w) { return r.indexOf(w) >= 0; }) ? 1 : 0;
    TYPES.forEach(function (x) { f["type_" + x] = t.txn_type === x ? 1 : 0; });
    CATS.forEach(function (x) { f["recv_" + x] = t.receiver_category === x ? 1 : 0; });
    return f;
  }

  /* Layer 1: rule engine. level 0 ok / 1 verify / 2 block */
  function ruleLayer(f) {
    var level = 0, reasons = [];
    function hit(cond, lvl, text) { if (cond) { level = Math.max(level, lvl); reasons.push({ level: lvl, text: text }); } }
    hit(f.receiver_complaints >= 5, 2, "Receiver reported by 5+ users");
    hit(f.type_COLLECT === 1 && f.suspicious_remark === 1, 2, "Collect request with scam-like remark");
    hit(f.amount_to_balance_ratio >= 0.95 && f.is_night === 1, 1, "Night-time account drain (95%+ of balance)");
    hit(f.txns_last_1h >= 6, 1, "Too many transactions in 1 hour");
    hit(f.near_limit_amount === 1 && f.txns_last_1h >= 3, 1, "Repeated near-limit amounts");
    hit(f.account_age_days < 7 && f.amount >= 20000, 1, "Brand-new account sending a large amount");
    return { level: level, reasons: reasons };
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  function walk(tree, x) {
    var n = 0;
    while (tree.f[n] >= 0) n = (x[tree.f[n]] <= tree.t[n]) ? tree.l[n] : tree.r[n];
    return tree.v[n];
  }

  /* Layer 2: ML model probability of fraud */
  function predict(model, f, features) {
    var x = features.map(function (k) { return f[k]; });
    var i, s;
    if (model.type === "lr") {
      s = model.intercept;
      for (i = 0; i < x.length; i++) s += model.coef[i] * ((x[i] - model.mean[i]) / model.scale[i]);
      return sigmoid(s);
    }
    if (model.type === "tree") return walk(model.tree, x);
    if (model.type === "rf") {
      s = 0;
      for (i = 0; i < model.trees.length; i++) s += walk(model.trees[i], x);
      return s / model.trees.length;
    }
    if (model.type === "gb") {
      s = model.init;
      for (i = 0; i < model.trees.length; i++) s += model.lr * walk(model.trees[i], x);
      return sigmoid(s);
    }
    throw new Error("unknown model type");
  }

  /* Layer 3: final decision */
  function finalDecision(ruleLevel, p) {
    var ml = p >= BLOCK_AT ? 2 : (p >= CHALLENGE_AT ? 1 : 0);
    return Math.max(ruleLevel, ml);
  }

  var api = { extractFeatures: extractFeatures, ruleLayer: ruleLayer, predict: predict,
              finalDecision: finalDecision, CHALLENGE_AT: CHALLENGE_AT, BLOCK_AT: BLOCK_AT };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.UPIShield = api;
})(typeof window !== "undefined" ? window : this);

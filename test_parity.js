// Proves the JavaScript engine gives the same answers as the Python models.
// Run:  node web/test_parity.js
const fs = require("fs"), path = require("path");
const E = require("./engine.js");
const M = JSON.parse(fs.readFileSync(path.join(__dirname, "model.json")));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "parity_cases.json")));
let maxDiff = {}, bad = 0, ruleBad = 0, finalBad = 0;
for (const c of cases) {
  const f = E.extractFeatures(c.input);
  const r = E.ruleLayer(f);
  if (r.level !== c.rule_level) ruleBad++;
  for (const name of Object.keys(M.models)) {
    const p = E.predict(M.models[name], f, M.features);
    const d = Math.abs(p - c.proba[name]);
    maxDiff[name] = Math.max(maxDiff[name] || 0, d);
    if (d > 1e-3) bad++;
  }
  const fin = E.finalDecision(r.level, E.predict(M.models["Random Forest"], f, M.features));
  if (fin !== c.final) finalBad++;
}
console.log("cases:", cases.length);
console.log("max |JS - Python| probability difference per model:", maxDiff);
console.log("probability mismatches > 0.001:", bad, "| rule-level mismatches:", ruleBad, "| final-decision mismatches:", finalBad);
process.exit(bad || ruleBad || finalBad ? 1 : 0);

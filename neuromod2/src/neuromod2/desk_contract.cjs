// A JSON batch validator for the portable desk format.
const fs = require("node:fs");

function validEvent(event) {
  if (!event || typeof event !== "object" || Array.isArray(event)) return false;
  const label = value => typeof value === "string" && value.length > 0 &&
    value.length <= 64 && !/[^A-Za-z0-9_.-]/.test(value);
  return label(event.event_key) && label(event.language) &&
    Number.isFinite(event.salience) && event.salience >= 0 && event.salience <= 1;
}

if (require.main === module) {
  const batch = JSON.parse(fs.readFileSync(0, "utf8"));
  process.stdout.write(JSON.stringify(batch.filter(validEvent)));
}
module.exports = {validEvent};

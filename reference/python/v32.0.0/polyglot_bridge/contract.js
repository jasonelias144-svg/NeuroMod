const BRIDGE_SCHEMA = {
  table: "bridge_events",
  fields: ["event_key", "language", "salience"],
  maxEntries: 16
};

function validateEvent(evt) {
  return Boolean(evt && evt.event_key && evt.language && typeof evt.salience === "number");
}

/* Keeps listening and fitting off the page's own thread. */
importScripts("engine.js");
onmessage = ({ data: { id, job, args } }) => {
  try { postMessage({ id, out: ShemaEngine[job](...args) }); }
  catch (e) { postMessage({ id, err: String(e && e.message || e) }); }
};

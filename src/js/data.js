/**
 * Static frontend configuration for SCP Anons PA System V6.
 */
(function initAnonsData(globalScope) {
  "use strict";

  const APP_CONFIG = Object.freeze({
    version: "2.3.0",
    debugStorageKey: "scp_anons_debug",
    apiBase: "/api",
  });

  const PROFILES = Object.freeze(["dry", "pa", "cassie", "emergency"]);

  globalScope.SCP_ANONS_DATA = Object.freeze({
    APP_CONFIG,
    PROFILES,
  });
})(window);

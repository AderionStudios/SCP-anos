/**
 * Static configuration and announcement catalog for SCP Anons PA System V6.
 */
(function initAnonsData(globalScope) {
  "use strict";

  const APP_CONFIG = Object.freeze({
    version: "1.2.0",
    audioBasePath: "assets/audio",
    downloadPrefix: "V6_",
    dryProfile: "dry",
    defaultEffectProfile: "pa",
    debugStorageKey: "scp_anons_debug",
    apiBase: "/api",
  });

  const LANGUAGES = Object.freeze(["tr", "en"]);
  const EVENTS = Object.freeze(["breach", "routine", "power"]);
  const PROFILES = Object.freeze(["dry", "pa", "cassie", "emergency"]);

  const ANNOUNCEMENT_TEXTS = Object.freeze({
    tr: Object.freeze({
      breach:
        "Dikkat. SCP yüz yetmiş üç muhafaza alanından kaçtı. " +
        "Sektör üç karantinaya alındı. Tüm personel güvenli bölgelere ilerlesin.",
      routine:
        "Tüm personelin dikkatine. İkinci vardiya başlamıştır. " +
        "Araştırma personeli görev yerlerine dönsün.",
      power:
        "Ana güç sistemi devre dışı. Acil durum jeneratörleri çalıştırılıyor. " +
        "Güvenlik personeli konumunu korusun.",
    }),
    en: Object.freeze({
      breach:
        "Attention. SCP one seven three has breached containment. " +
        "Sector three is now under quarantine. " +
        "All personnel proceed to the nearest secure area.",
      routine:
        "Attention all personnel. The second shift has commenced. " +
        "Research personnel, return to your assigned stations.",
      power:
        "Main power is offline. Emergency generators are starting. " +
        "Security personnel, maintain your positions.",
    }),
  });

  globalScope.SCP_ANONS_DATA = Object.freeze({
    APP_CONFIG,
    LANGUAGES,
    EVENTS,
    PROFILES,
    ANNOUNCEMENT_TEXTS,
  });
})(window);

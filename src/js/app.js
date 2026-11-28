/**
 * Main UI controller for SCP Anons PA System V6.
 * Enable debug logs via `?debug=true` in the URL or
 * `localStorage.setItem("scp_anons_debug", "true")`.
 */
(function initAnonsApp(globalScope) {
  "use strict";

  const { APP_CONFIG, ANNOUNCEMENT_TEXTS } = globalScope.SCP_ANONS_DATA;

  /**
   * Check whether verbose debug logging is enabled.
   * @returns {boolean}
   */
  function isDebugEnabled() {
    try {
      const params = new URLSearchParams(globalScope.location.search);
      if (params.get("debug") === "true") {
        return true;
      }
      return globalScope.localStorage.getItem(APP_CONFIG.debugStorageKey) === "true";
    } catch (_error) {
      return false;
    }
  }

  /**
   * Emit a structured debug log when debug mode is active.
   * @param {string} message
   * @param {Record<string, unknown>} [details]
   */
  function logDebug(message, details) {
    if (!isDebugEnabled()) {
      return;
    }
    if (details) {
      console.debug(`[SCP-Anons] ${message}`, details);
      return;
    }
    console.debug(`[SCP-Anons] ${message}`);
  }

  /**
   * Look up a required DOM element by ID.
   * @param {string} elementId
   * @returns {HTMLElement}
   */
  function getRequiredElement(elementId) {
    const element = document.getElementById(elementId);
    if (!element) {
      throw new Error(`Required DOM element not found: #${elementId}`);
    }
    return element;
  }

  /**
   * Build the canonical audio track key from user selections.
   * @param {string} lang
   * @param {string} eventName
   * @param {string} profile
   * @returns {string}
   */
  function buildAudioKey(lang, eventName, profile) {
    return `${lang}_${eventName}_${profile}`;
  }

  /**
   * Build the relative URL for a WAV audio file.
   * @param {string} audioKey
   * @returns {string}
   */
  function buildAudioPath(audioKey) {
    return `${APP_CONFIG.audioBasePath}/${audioKey}.wav`;
  }

  /**
   * Build the suggested filename for WAV downloads.
   * @param {string} audioKey
   * @returns {string}
   */
  function buildDownloadName(audioKey) {
    return `${APP_CONFIG.downloadPrefix}${audioKey}.wav`;
  }

  /**
   * Retrieve the transcript text for a language and event pair.
   * @param {string} lang
   * @param {string} eventName
   * @returns {string}
   */
  function getTranscriptText(lang, eventName) {
    const langTexts = ANNOUNCEMENT_TEXTS[lang];
    if (!langTexts || !langTexts[eventName]) {
      return "";
    }
    return langTexts[eventName];
  }

  /**
   * Display or clear a status error message in the UI.
   * @param {HTMLElement} statusEl
   * @param {string} message
   */
  function setStatusMessage(statusEl, message) {
    statusEl.textContent = message;
    statusEl.hidden = message.length === 0;
  }

  /**
   * Update the audio element source and optionally start playback.
   * @param {HTMLAudioElement} audioEl
   * @param {string} audioPath
   * @param {boolean} shouldPlay
   * @param {HTMLElement} statusEl
   */
  function updateAudioSource(audioEl, audioPath, shouldPlay, statusEl) {
    audioEl.pause();
    audioEl.src = audioPath;
    setStatusMessage(statusEl, "");

    if (!shouldPlay) {
      return;
    }

    const playPromise = audioEl.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch((error) => {
        logDebug("Audio playback was blocked or failed", {
          audioPath,
          error: String(error),
        });
      });
    }
  }

  /**
   * Update the WAV download link attributes.
   * @param {HTMLAnchorElement} linkEl
   * @param {string} audioPath
   * @param {string} filename
   */
  function updateDownloadLink(linkEl, audioPath, filename) {
    linkEl.href = audioPath;
    linkEl.download = filename;
  }

  /**
   * Update the displayed announcement transcript.
   * @param {HTMLElement} msgEl
   * @param {string} text
   */
  function updateTranscript(msgEl, text) {
    msgEl.textContent = text;
  }

  /**
   * Toggle between the dry reference profile and the last selected effect profile.
   * @param {HTMLSelectElement} profileEl
   * @param {{ lastEffectProfile: string }} state
   */
  function toggleCompareProfile(profileEl, state) {
    if (profileEl.value === APP_CONFIG.dryProfile) {
      profileEl.value = state.lastEffectProfile;
      return;
    }
    profileEl.value = APP_CONFIG.dryProfile;
  }

  /**
   * Synchronize audio playback, download link, and transcript with current inputs.
   * @param {Record<string, HTMLElement>} elements
   * @param {{ lastEffectProfile: string }} state
   * @param {boolean} shouldPlay
   */
  function syncView(elements, state, shouldPlay) {
    const lang = elements.lang.value;
    const eventName = elements.event.value;
    const profile = elements.profile.value;
    const audioKey = buildAudioKey(lang, eventName, profile);
    const audioPath = buildAudioPath(audioKey);

    if (profile !== APP_CONFIG.dryProfile) {
      state.lastEffectProfile = profile;
    }

    updateAudioSource(elements.audio, audioPath, shouldPlay, elements.status);
    updateDownloadLink(elements.save, audioPath, buildDownloadName(audioKey));
    updateTranscript(elements.msg, getTranscriptText(lang, eventName));

    logDebug("View synchronized", { audioKey, audioPath, shouldPlay });
  }

  /**
   * Wire up DOM listeners and initialize the application state.
   */
  function initApp() {
    const elements = {
      lang: getRequiredElement("lang"),
      event: getRequiredElement("event"),
      profile: getRequiredElement("profile"),
      msg: getRequiredElement("msg"),
      status: getRequiredElement("status"),
      audio: getRequiredElement("audio"),
      compare: getRequiredElement("compare"),
      save: getRequiredElement("save"),
    };

    const state = {
      lastEffectProfile: APP_CONFIG.defaultEffectProfile,
    };

    for (const selectEl of [elements.lang, elements.event, elements.profile]) {
      selectEl.addEventListener("change", () => syncView(elements, state, false));
    }

    elements.compare.addEventListener("click", () => {
      toggleCompareProfile(elements.profile, state);
      syncView(elements, state, true);
    });

    elements.audio.addEventListener("error", () => {
      const failedSrc = elements.audio.getAttribute("src") || "";
      setStatusMessage(
        elements.status,
        `Ses dosyası yüklenemedi: ${failedSrc}`
      );
      logDebug("Audio element reported an error", { failedSrc });
    });

    syncView(elements, state, false);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})(window);

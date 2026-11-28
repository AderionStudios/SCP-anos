/**
 * Main UI controller for SCP Anons PA System V6 and Piper ONNX Studio.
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
   * Update an audio element source and optionally start playback.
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
   * Update a WAV download link's attributes.
   * @param {HTMLAnchorElement} linkEl
   * @param {string} audioPath
   * @param {string} filename
   */
  function updateDownloadLink(linkEl, audioPath, filename) {
    linkEl.href = audioPath;
    linkEl.download = filename;
    linkEl.hidden = false;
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
   * Synchronize preset audio playback, download link, and transcript.
   * @param {Record<string, HTMLElement>} elements
   * @param {{ lastEffectProfile: string }} state
   * @param {boolean} shouldPlay
   */
  function syncPresetView(elements, state, shouldPlay) {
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
    logDebug("Preset view synchronized", { audioKey, audioPath, shouldPlay });
  }

  /**
   * Populate the ONNX model dropdown from server metadata.
   * @param {HTMLSelectElement} selectEl
   * @param {Array<{ id: string, name: string, language: string }>} models
   */
  function renderModelOptions(selectEl, models) {
    selectEl.innerHTML = "";
    if (models.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "Yüklü model yok — yukarıdan .onnx yükleyin";
      selectEl.appendChild(emptyOpt);
      return;
    }
    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = `${model.name} (${model.language})`;
      selectEl.appendChild(option);
    }
  }

  /**
   * Fetch installed Piper ONNX models from the local API.
   * @param {HTMLSelectElement} selectEl
   * @param {HTMLElement} statusEl
   */
  async function refreshModels(selectEl, statusEl) {
    const response = await fetch(`${APP_CONFIG.apiBase}/models`);
    if (!response.ok) {
      throw new Error(`Model listesi alınamadı (HTTP ${response.status})`);
    }
    const payload = await response.json();
    renderModelOptions(selectEl, payload.models || []);
    setStatusMessage(statusEl, "");
  }

  /**
   * Upload a new .onnx and .onnx.json pair to the local server.
   * @param {Record<string, HTMLElement>} studio
   */
  async function handleModelUpload(studio) {
    const onnxInput = studio.onnxFile;
    const configInput = studio.configFile;
    if (!onnxInput.files[0] || !configInput.files[0]) {
      setStatusMessage(
        studio.status,
        "Lütfen hem model (.onnx/.pt/.ckpt) hem yapılandırma (.json) seçin."
      );
      return;
    }

    const selectedName = onnxInput.files[0].name.toLowerCase();
    const needsConvert = selectedName.endsWith(".pt") || selectedName.endsWith(".ckpt");
    const formData = new FormData();
    formData.append("onnx_file", onnxInput.files[0]);
    formData.append("config_file", configInput.files[0]);

    studio.uploadBtn.disabled = true;
    setStatusMessage(
      studio.status,
      needsConvert ? "Checkpoint .onnx formatına dönüştürülüyor..." : ""
    );
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/models/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Model yüklenemedi.");
      }
      await refreshModels(studio.model, studio.status);
      if (payload.model && payload.model.id) {
        studio.model.value = payload.model.id;
      }
      studio.uploadForm.reset();
      logDebug("Uploaded Piper model", payload);
    } catch (error) {
      setStatusMessage(studio.status, String(error.message || error));
    } finally {
      studio.uploadBtn.disabled = false;
    }
  }

  /**
   * Request live Piper TTS synthesis with PA DSP effects from the local server.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ studioUrl: string | null }} state
   */
  async function handleSynthesize(studio, state) {
    const modelId = studio.model.value;
    const text = studio.text.value.trim();
    const profile = studio.profile.value;
    const includeChime = studio.chime.checked;

    if (!modelId) {
      setStatusMessage(studio.status, "Önce bir .onnx ses modeli yükleyin.");
      return;
    }
    if (!text) {
      setStatusMessage(studio.status, "Lütfen anons metnini yazın.");
      return;
    }

    studio.generateBtn.disabled = true;
    setStatusMessage(studio.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_id: modelId,
          text,
          profile,
          include_chime: includeChime,
        }),
      });
      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.detail || `Sentez hatası (HTTP ${response.status})`);
      }

      const wavBlob = await response.blob();
      if (state.studioUrl) {
        URL.revokeObjectURL(state.studioUrl);
      }
      state.studioUrl = URL.createObjectURL(wavBlob);
      const filename = `V6_custom_${modelId}_${profile}.wav`;
      updateAudioSource(studio.audio, state.studioUrl, true, studio.status);
      updateDownloadLink(studio.save, state.studioUrl, filename);
      logDebug("Synthesized custom announcement", { modelId, profile, includeChime });
    } catch (error) {
      setStatusMessage(studio.status, String(error.message || error));
    } finally {
      studio.generateBtn.disabled = false;
    }
  }

  /**
   * Probe the local Python API and enable or disable the ONNX Studio panel.
   * @param {Record<string, HTMLElement>} studio
   */
  async function connectStudioBackend(studio) {
    if (globalScope.location.protocol === "file:") {
      studio.hint.textContent =
        "Canlı ONNX stüdyosu için yerel sunucuyu başlatın: uv run scp-anons";
      studio.uploadBtn.disabled = true;
      studio.generateBtn.disabled = true;
      return;
    }

    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/health`);
      if (!response.ok) {
        throw new Error("API offline");
      }
      studio.hint.textContent =
        "Yerel Piper ONNX sunucusu aktif — model yükleyip anons üretebilirsiniz.";
      studio.hint.classList.add("online");
      await refreshModels(studio.model, studio.status);
    } catch (_error) {
      studio.hint.textContent =
        "Yerel sunucuya ulaşılamadı. Başlatmak için: uv run scp-anons";
      studio.uploadBtn.disabled = true;
      studio.generateBtn.disabled = true;
    }
  }

  /**
   * Wire up preset player and ONNX studio controls.
   */
  function initApp() {
    const presetElements = {
      lang: getRequiredElement("lang"),
      event: getRequiredElement("event"),
      profile: getRequiredElement("profile"),
      msg: getRequiredElement("msg"),
      status: getRequiredElement("status"),
      audio: getRequiredElement("audio"),
      compare: getRequiredElement("compare"),
      save: getRequiredElement("save"),
    };

    const studioElements = {
      hint: getRequiredElement("studio-hint"),
      uploadForm: getRequiredElement("upload-form"),
      onnxFile: getRequiredElement("onnx-file"),
      configFile: getRequiredElement("config-file"),
      uploadBtn: getRequiredElement("upload-btn"),
      model: getRequiredElement("studio-model"),
      profile: getRequiredElement("studio-profile"),
      text: getRequiredElement("studio-text"),
      chime: getRequiredElement("studio-chime"),
      status: getRequiredElement("studio-status"),
      audio: getRequiredElement("studio-audio"),
      generateBtn: getRequiredElement("studio-generate"),
      save: getRequiredElement("studio-save"),
    };

    const state = {
      lastEffectProfile: APP_CONFIG.defaultEffectProfile,
      studioUrl: null,
    };

    for (const selectEl of [
      presetElements.lang,
      presetElements.event,
      presetElements.profile,
    ]) {
      selectEl.addEventListener("change", () =>
        syncPresetView(presetElements, state, false)
      );
    }

    presetElements.compare.addEventListener("click", () => {
      toggleCompareProfile(presetElements.profile, state);
      syncPresetView(presetElements, state, true);
    });

    presetElements.audio.addEventListener("error", () => {
      const failedSrc = presetElements.audio.getAttribute("src") || "";
      setStatusMessage(
        presetElements.status,
        `Ses dosyası yüklenemedi: ${failedSrc}`
      );
      logDebug("Audio element reported an error", { failedSrc });
    });

    studioElements.uploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleModelUpload(studioElements);
    });

    studioElements.generateBtn.addEventListener("click", () => {
      handleSynthesize(studioElements, state);
    });

    syncPresetView(presetElements, state, false);
    connectStudioBackend(studioElements);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})(window);

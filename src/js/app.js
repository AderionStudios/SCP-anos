/**
 * Main UI controller for SCP Anons PA System V6 — Dynamic Pattern PA & WAV Studio.
 * Enable debug logs via `?debug=true` in the URL or
 * `localStorage.setItem("scp_anons_debug", "true")`.
 */
(function initAnonsApp(globalScope) {
  "use strict";

  const { APP_CONFIG } = globalScope.SCP_ANONS_DATA;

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
   * Display or clear a status error message in the UI.
   * @param {HTMLElement} statusEl
   * @param {string} message
   */
  function setStatusMessage(statusEl, message) {
    statusEl.textContent = message;
    statusEl.hidden = message.length === 0;
  }

  /**
   * Substitute {placeholder} tokens in a template string.
   * @param {string} pattern
   * @param {Record<string, string>} values
   * @returns {string}
   */
  function renderPatternText(pattern, values) {
    return pattern.replace(/\{([A-Za-z0-9_]+)\}/g, (_match, key) => {
      return values[key] !== undefined ? values[key] : `{${key}}`;
    });
  }

  /**
   * Render dynamic input fields for the currently selected announcement template.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  function renderTemplateSlots(ui, state) {
    const selectedId = ui.templateSelect.value;
    const template = state.templates.find((item) => item.id === selectedId);
    ui.slotFields.innerHTML = "";

    if (!template) {
      return;
    }

    const slotValues = { ...(template.defaults || {}) };
    const syncPreview = () => {
      ui.text.value = renderPatternText(template.pattern, slotValues);
    };

    for (const key of template.placeholders || []) {
      const wrapper = document.createElement("div");
      wrapper.className = "field-group";

      const label = document.createElement("label");
      label.setAttribute("for", `slot-${key}`);
      label.textContent = key.toUpperCase();

      const input = document.createElement("input");
      input.id = `slot-${key}`;
      input.type = "text";
      input.value = slotValues[key] || "";
      input.placeholder = `{${key}}`;
      input.addEventListener("input", () => {
        slotValues[key] = input.value;
        syncPreview();
      });

      wrapper.appendChild(label);
      wrapper.appendChild(input);
      ui.slotFields.appendChild(wrapper);
    }

    syncPreview();
    logDebug("Rendered template slots", { id: template.id, slots: template.placeholders });
  }

  /**
   * Populate the template dropdown from server data.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  function renderTemplateSelect(ui, state) {
    const previous = ui.templateSelect.value;
    ui.templateSelect.innerHTML = "";

    for (const item of state.templates) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.name;
      ui.templateSelect.appendChild(option);
    }

    if (previous && state.templates.some((item) => item.id === previous)) {
      ui.templateSelect.value = previous;
    }
    renderTemplateSlots(ui, state);
  }

  /**
   * Fetch all announcement templates from the API.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function refreshTemplates(ui, state) {
    const response = await fetch(`${APP_CONFIG.apiBase}/templates`);
    if (!response.ok) {
      throw new Error(`Şablonlar alınamadı (HTTP ${response.status})`);
    }
    const payload = await response.json();
    state.templates = payload.templates || [];
    renderTemplateSelect(ui, state);
  }

  /**
   * Save a new custom template with {placeholder} tokens.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handleSaveTemplate(ui, state) {
    const name = ui.tplName.value.trim();
    const pattern = ui.tplPattern.value.trim();
    if (!name || !pattern) {
      setStatusMessage(ui.status, "Şablon adı ve metni boş olamaz.");
      return;
    }

    ui.tplSaveBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/templates`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, pattern, language: "tr", defaults: {} }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Şablon kaydedilemedi.");
      }
      await refreshTemplates(ui, state);
      if (payload.template && payload.template.id) {
        ui.templateSelect.value = payload.template.id;
        renderTemplateSlots(ui, state);
      }
      ui.templateForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.tplSaveBtn.disabled = false;
    }
  }

  /**
   * Delete the currently selected template.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handleDeleteTemplate(ui, state) {
    const selectedId = ui.templateSelect.value;
    if (!selectedId) {
      return;
    }
    const response = await fetch(`${APP_CONFIG.apiBase}/templates/${selectedId}`, {
      method: "DELETE",
    });
    if (!response.ok) {
      setStatusMessage(ui.status, "Şablon silinemedi.");
      return;
    }
    await refreshTemplates(ui, state);
  }

  /**
   * Populate the model dropdown for the active TTS engine.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  function renderModelOptions(ui, state) {
    const engine = ui.engine.value;
    ui.uploadForm.hidden = engine !== "piper";
    ui.kokoroUploadForm.hidden = engine !== "kokoro";
    ui.xttsUploadForm.hidden = engine !== "xtts";
    ui.edgeOptions.hidden = engine !== "edge";
    ui.cloudOptions.hidden = engine !== "gemini" && engine !== "elevenlabs";
    ui.geminiStyleGroup.hidden = engine !== "gemini";
    ui.xttsOptions.hidden = engine !== "xtts";

    const engineLists = {
      edge: state.edgeVoices,
      gemini: state.geminiVoices,
      elevenlabs: state.elevenlabsVoices,
      piper: state.piperModels,
      kokoro: state.kokoroVoices,
      xtts: state.xttsSpeakers,
    };
    const items = engineLists[engine] || [];
    ui.model.innerHTML = "";

    if (items.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "Yüklü ses/model yok — aşağıdan yükleyin";
      ui.model.appendChild(emptyOpt);
      return;
    }

    for (const item of items) {
      const option = document.createElement("option");
      option.value = item.id;
      const tag =
        engine === "kokoro"
          ? `lang:${item.lang_code}`
          : engine === "xtts"
            ? `${item.duration_seconds}s WAV`
            : item.language;
      option.textContent = `${item.name} (${tag})`;
      ui.model.appendChild(option);
    }
  }

  /**
   * Fetch installed voices/models for all engines from the local API.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function refreshModels(ui, state) {
    const response = await fetch(`${APP_CONFIG.apiBase}/models`);
    if (!response.ok) {
      throw new Error(`Model listesi alınamadı (HTTP ${response.status})`);
    }
    const payload = await response.json();
    state.piperModels = payload.models || [];
    state.kokoroVoices = payload.kokoro_voices || [];
    state.edgeVoices = payload.edge_voices || [];
    state.geminiVoices = payload.gemini_voices || [];
    state.elevenlabsVoices = payload.elevenlabs_voices || [];
    state.xttsSpeakers = payload.xtts_speakers || [];
    renderModelOptions(ui, state);
  }

  /**
   * Render the saved and uploaded WAV library list.
   * @param {Record<string, HTMLElement>} ui
   * @param {Array<{ id: string, name: string, duration_seconds: number }>} items
   */
  function renderLibraryList(ui, items) {
    ui.libraryList.innerHTML = "";
    if (items.length === 0) {
      const empty = document.createElement("li");
      empty.className = "library-meta";
      empty.textContent = "Henüz kayıtlı veya yüklenmiş WAV anons yok.";
      ui.libraryList.appendChild(empty);
      return;
    }

    for (const item of items) {
      const li = document.createElement("li");
      li.className = "library-item";

      const header = document.createElement("div");
      header.className = "library-header";

      const title = document.createElement("strong");
      title.textContent = `${item.name} (${item.duration_seconds}s)`;

      const actions = document.createElement("div");
      actions.className = "actions";

      const downloadLink = document.createElement("a");
      downloadLink.className = "action-link";
      downloadLink.href = `${APP_CONFIG.apiBase}/library/${item.id}`;
      downloadLink.download = `${item.id}.wav`;
      downloadLink.textContent = "İndir";

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger";
      delBtn.textContent = "Sil";
      delBtn.addEventListener("click", async () => {
        await fetch(`${APP_CONFIG.apiBase}/library/${item.id}`, { method: "DELETE" });
        await refreshLibrary(ui);
      });

      actions.appendChild(downloadLink);
      actions.appendChild(delBtn);
      header.appendChild(title);
      header.appendChild(actions);

      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = `${APP_CONFIG.apiBase}/library/${item.id}`;

      li.appendChild(header);
      li.appendChild(audio);
      ui.libraryList.appendChild(li);
    }
  }

  /**
   * Fetch saved WAV announcements from the API.
   * @param {Record<string, HTMLElement>} ui
   */
  async function refreshLibrary(ui) {
    const response = await fetch(`${APP_CONFIG.apiBase}/library`);
    if (!response.ok) {
      throw new Error(`WAV kütüphanesi alınamadı (HTTP ${response.status})`);
    }
    const payload = await response.json();
    renderLibraryList(ui, payload.items || []);
  }

  /**
   * Upload a standard .wav file directly to the library.
   * @param {Record<string, HTMLElement>} ui
   */
  async function handleLibraryUpload(ui) {
    const file = ui.libraryWavFile.files[0];
    if (!file) {
      setStatusMessage(ui.libraryStatus, "Lütfen bir .wav dosyası seçin.");
      return;
    }

    const formData = new FormData();
    formData.append("wav_file", file);
    ui.libraryUploadBtn.disabled = true;
    setStatusMessage(ui.libraryStatus, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/library/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "WAV yüklenemedi.");
      }
      ui.libraryUploadForm.reset();
      await refreshLibrary(ui);
    } catch (error) {
      setStatusMessage(ui.libraryStatus, String(error.message || error));
    } finally {
      ui.libraryUploadBtn.disabled = false;
    }
  }

  /**
   * Upload a Piper model (.onnx/.pt/.ckpt) and JSON config.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handlePiperUpload(ui, state) {
    if (!ui.onnxFile.files[0] || !ui.configFile.files[0]) {
      setStatusMessage(ui.status, "Hem model hem JSON yapılandırması seçin.");
      return;
    }
    const formData = new FormData();
    formData.append("onnx_file", ui.onnxFile.files[0]);
    formData.append("config_file", ui.configFile.files[0]);

    ui.uploadBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/models/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Model yüklenemedi.");
      }
      await refreshModels(ui, state);
      if (payload.model && payload.model.id) {
        ui.model.value = payload.model.id;
      }
      ui.uploadForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.uploadBtn.disabled = false;
    }
  }

  /**
   * Upload a Kokoro-82M .pt voice embedding.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handleKokoroUpload(ui, state) {
    if (!ui.kokoroFile.files[0]) {
      setStatusMessage(ui.status, "Lütfen bir Kokoro .pt dosyası seçin.");
      return;
    }
    const formData = new FormData();
    formData.append("pt_file", ui.kokoroFile.files[0]);

    ui.kokoroUploadBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/kokoro/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Kokoro sesi yüklenemedi.");
      }
      await refreshModels(ui, state);
      if (payload.voice && payload.voice.id) {
        ui.model.value = payload.voice.id;
      }
      ui.kokoroUploadForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.kokoroUploadBtn.disabled = false;
    }
  }

  /**
   * Upload a reference WAV speaker sample for offline XTTS-v2 voice cloning.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handleXttsUpload(ui, state) {
    if (!ui.xttsFile.files[0]) {
      setStatusMessage(ui.status, "Lütfen bir referans .wav dosyası seçin.");
      return;
    }
    const formData = new FormData();
    formData.append("wav_file", ui.xttsFile.files[0]);

    ui.xttsUploadBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/xtts/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "XTTS referans WAV yüklenemedi.");
      }
      await refreshModels(ui, state);
      if (payload.speaker && payload.speaker.id) {
        ui.model.value = payload.speaker.id;
      }
      ui.xttsUploadForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.xttsUploadBtn.disabled = false;
    }
  }

  /**
   * Populate the RVC model dropdown from local & sidecar models.
   * @param {Record<string, HTMLElement>} ui
   * @param {Array<string>} models
   */
  function renderRvcModels(ui, models) {
    const prev = ui.rvcModel.value;
    ui.rvcModel.innerHTML = "";
    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Yüklü RVC modeli yok — aşağıdan .pth yükleyin";
      ui.rvcModel.appendChild(opt);
      return;
    }
    for (const name of models) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      ui.rvcModel.appendChild(opt);
    }
    if (prev && models.includes(prev)) {
      ui.rvcModel.value = prev;
    }
  }

  /**
   * Fetch available RVC models from the API.
   * @param {Record<string, HTMLElement>} ui
   */
  async function refreshRvcModels(ui) {
    const response = await fetch(`${APP_CONFIG.apiBase}/rvc/models`);
    if (!response.ok) {
      return;
    }
    const payload = await response.json();
    renderRvcModels(ui, payload.models || []);
  }

  /**
   * Upload an RVC .pth (and optional .index) model directly from the web UI.
   * @param {Record<string, HTMLElement>} ui
   */
  async function handleRvcUpload(ui) {
    const pth = ui.rvcPthFile.files[0];
    if (!pth) {
      setStatusMessage(ui.status, "Lütfen bir RVC .pth dosyası seçin.");
      return;
    }
    const formData = new FormData();
    formData.append("pth_file", pth);
    if (ui.rvcIndexFile.files[0]) {
      formData.append("index_file", ui.rvcIndexFile.files[0]);
    }
    ui.rvcUploadBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/rvc/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "RVC modeli yüklenemedi.");
      }
      await refreshRvcModels(ui);
      if (payload.model && payload.model.id) {
        ui.rvcModel.value = payload.model.id;
      }
      ui.useRvc.checked = true;
      ui.rvcOptions.hidden = false;
      ui.rvcUploadForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.rvcUploadBtn.disabled = false;
    }
  }

  /**
   * Render the editable phonetic pronunciation lexicon list.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, string>} entries
   */
  function renderLexiconList(ui, entries) {
    ui.lexiconList.innerHTML = "";
    const keys = Object.keys(entries).sort();
    for (const term of keys) {
      const li = document.createElement("li");
      li.className = "library-item";
      const row = document.createElement("div");
      row.className = "library-header";

      const text = document.createElement("span");
      text.textContent = `${term} → ${entries[term]}`;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger";
      delBtn.textContent = "Sil";
      delBtn.addEventListener("click", async () => {
        await fetch(`${APP_CONFIG.apiBase}/lexicon/${encodeURIComponent(term)}`, {
          method: "DELETE",
        });
        await refreshLexicon(ui);
      });

      row.appendChild(text);
      row.appendChild(delBtn);
      li.appendChild(row);
      ui.lexiconList.appendChild(li);
    }
  }

  /**
   * Fetch phonetic pronunciation lexicon entries from the API.
   * @param {Record<string, HTMLElement>} ui
   */
  async function refreshLexicon(ui) {
    const response = await fetch(`${APP_CONFIG.apiBase}/lexicon`);
    if (!response.ok) {
      return;
    }
    const payload = await response.json();
    renderLexiconList(ui, payload.entries || {});
  }

  /**
   * Save a new custom phonetic pronunciation rule.
   * @param {Record<string, HTMLElement>} ui
   */
  async function handleSaveLexicon(ui) {
    const term = ui.lexTerm.value.trim();
    const phonetic = ui.lexPhonetic.value.trim();
    if (!term || !phonetic) {
      return;
    }
    ui.lexSaveBtn.disabled = true;
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/lexicon`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ term, phonetic }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Telaffuz kuralı eklenemedi.");
      }
      renderLexiconList(ui, payload.entries || {});
      ui.lexiconForm.reset();
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.lexSaveBtn.disabled = false;
    }
  }

  /**
   * Synthesize the rendered announcement with PA DSP effects and optional save.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function handleSynthesize(ui, state) {
    const engine = ui.engine.value;
    const modelId = ui.model.value;
    const text = ui.text.value.trim();
    const profile = ui.profile.value;
    const alarmType = ui.alarm.value;
    const saveName = ui.saveName.value.trim() || null;

    if (!modelId) {
      setStatusMessage(ui.status, "Önce bir ses modeli yükleyin.");
      return;
    }
    if (!text) {
      setStatusMessage(ui.status, "Anons metni boş olamaz.");
      return;
    }

    ui.generateBtn.disabled = true;
    setStatusMessage(ui.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine,
          model_id: modelId,
          text,
          profile,
          alarm_type: alarmType,
          include_chime: alarmType !== "none",
          edge_rate: ui.edgeRate.value,
          edge_pitch: ui.edgePitch.value,
          speed: parseFloat(ui.speed.value),
          pitch_semitones: parseFloat(ui.pitch.value),
          apply_pronunciation: ui.pronunciation.checked,
          use_rvc: ui.useRvc.checked,
          rvc_model: ui.rvcModel.value.trim() || null,
          rvc_pitch: parseInt(ui.rvcPitch.value, 10) || 0,
          api_key: ui.cloudApiKey.value.trim() || null,
          style_prompt: ui.geminiStyle.value.trim() || null,
          xtts_language: ui.xttsLanguage.value,
          save_name: saveName,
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
      ui.audio.pause();
      ui.audio.src = state.studioUrl;
      ui.audio.play().catch(() => {});

      ui.saveLink.href = state.studioUrl;
      ui.saveLink.download = `${saveName || `V6_${engine}_${modelId}_${profile}`}.wav`;
      ui.saveLink.hidden = false;

      if (saveName) {
        ui.saveName.value = "";
        await refreshLibrary(ui);
      }
    } catch (error) {
      setStatusMessage(ui.status, String(error.message || error));
    } finally {
      ui.generateBtn.disabled = false;
    }
  }

  /**
   * Connect to the local FastAPI server and hydrate templates, models, and library.
   * @param {Record<string, HTMLElement>} ui
   * @param {Record<string, any>} state
   */
  async function connectBackend(ui, state) {
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/health`);
      if (!response.ok) {
        throw new Error("Offline");
      }
      const health = await response.json();
      const kokoroNote = health.kokoro_available ? "Kokoro hazır" : "Kokoro yok";
      const edgeNote = health.edge_tts_available ? "Edge-TTS hazır" : "Edge-TTS yok";
      const rvcNote = health.rvc_available ? "RVC yerleşik hazır" : "RVC yok";
      ui.hint.textContent =
        `Sunucu aktif (v${health.version}) · ${edgeNote} · Piper · ${kokoroNote} · ${rvcNote}`;
      ui.hint.classList.add("online");

      await Promise.all([
        refreshTemplates(ui, state),
        refreshModels(ui, state),
        refreshLibrary(ui),
        refreshLexicon(ui),
        refreshRvcModels(ui),
      ]);
    } catch (_error) {
      ui.hint.textContent =
        "Yerel sunucuya ulaşılamadı. Başlatmak için: uv run scp-anons";
    }
  }

  /**
   * Wire up DOM listeners and bootstrap the studio.
   */
  function initApp() {
    const ui = {
      hint: getRequiredElement("studio-hint"),
      templateSelect: getRequiredElement("template-select"),
      templateDeleteBtn: getRequiredElement("template-delete-btn"),
      slotFields: getRequiredElement("slot-fields"),
      templateForm: getRequiredElement("template-form"),
      tplName: getRequiredElement("tpl-name"),
      tplPattern: getRequiredElement("tpl-pattern"),
      tplSaveBtn: getRequiredElement("tpl-save-btn"),
      engine: getRequiredElement("studio-engine"),
      model: getRequiredElement("studio-model"),
      edgeOptions: getRequiredElement("edge-options"),
      edgeRate: getRequiredElement("edge-rate"),
      edgePitch: getRequiredElement("edge-pitch"),
      cloudOptions: getRequiredElement("cloud-options"),
      cloudApiKey: getRequiredElement("cloud-api-key"),
      geminiStyleGroup: getRequiredElement("gemini-style-group"),
      geminiStyle: getRequiredElement("gemini-style"),
      xttsOptions: getRequiredElement("xtts-options"),
      xttsLanguage: getRequiredElement("xtts-language"),
      profile: getRequiredElement("studio-profile"),
      speed: getRequiredElement("studio-speed"),
      speedValue: getRequiredElement("speed-value"),
      pitch: getRequiredElement("studio-pitch"),
      pitchValue: getRequiredElement("pitch-value"),
      dspResetBtn: getRequiredElement("dsp-reset-btn"),
      useRvc: getRequiredElement("studio-use-rvc"),
      rvcOptions: getRequiredElement("rvc-options"),
      rvcModel: getRequiredElement("rvc-model"),
      rvcPitch: getRequiredElement("rvc-pitch"),
      pronunciation: getRequiredElement("studio-pronunciation"),
      lexiconForm: getRequiredElement("lexicon-form"),
      lexTerm: getRequiredElement("lex-term"),
      lexPhonetic: getRequiredElement("lex-phonetic"),
      lexSaveBtn: getRequiredElement("lex-save-btn"),
      lexiconList: getRequiredElement("lexicon-list"),
      saveName: getRequiredElement("studio-save-name"),
      text: getRequiredElement("studio-text"),
      alarm: getRequiredElement("studio-alarm"),
      status: getRequiredElement("studio-status"),
      audio: getRequiredElement("studio-audio"),
      generateBtn: getRequiredElement("studio-generate"),
      saveLink: getRequiredElement("studio-save"),
      uploadForm: getRequiredElement("upload-form"),
      onnxFile: getRequiredElement("onnx-file"),
      configFile: getRequiredElement("config-file"),
      uploadBtn: getRequiredElement("upload-btn"),
      kokoroUploadForm: getRequiredElement("kokoro-upload-form"),
      kokoroFile: getRequiredElement("kokoro-file"),
      kokoroUploadBtn: getRequiredElement("kokoro-upload-btn"),
      xttsUploadForm: getRequiredElement("xtts-upload-form"),
      xttsFile: getRequiredElement("xtts-file"),
      xttsUploadBtn: getRequiredElement("xtts-upload-btn"),
      rvcUploadForm: getRequiredElement("rvc-upload-form"),
      rvcPthFile: getRequiredElement("rvc-pth-file"),
      rvcIndexFile: getRequiredElement("rvc-index-file"),
      rvcUploadBtn: getRequiredElement("rvc-upload-btn"),
      libraryUploadForm: getRequiredElement("library-upload-form"),
      libraryWavFile: getRequiredElement("library-wav-file"),
      libraryUploadBtn: getRequiredElement("library-upload-btn"),
      libraryStatus: getRequiredElement("library-status"),
      libraryList: getRequiredElement("library-list"),
    };

    const state = {
      templates: [],
      piperModels: [],
      kokoroVoices: [],
      edgeVoices: [],
      geminiVoices: [],
      elevenlabsVoices: [],
      xttsSpeakers: [],
      studioUrl: null,
    };

    ui.templateSelect.addEventListener("change", () => renderTemplateSlots(ui, state));
    ui.templateDeleteBtn.addEventListener("click", () => handleDeleteTemplate(ui, state));
    ui.templateForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleSaveTemplate(ui, state);
    });
    ui.engine.addEventListener("change", () => {
      renderModelOptions(ui, state);
      setStatusMessage(ui.status, "");
    });
    ui.uploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handlePiperUpload(ui, state);
    });
    ui.kokoroUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleKokoroUpload(ui, state);
    });
    ui.xttsUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleXttsUpload(ui, state);
    });
    ui.rvcUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleRvcUpload(ui);
    });
    ui.libraryUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleLibraryUpload(ui);
    });
    ui.lexiconForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleSaveLexicon(ui);
    });
    const syncDspLabels = () => {
      ui.speedValue.textContent = `${parseFloat(ui.speed.value).toFixed(2)}x`;
      const pitchNum = parseFloat(ui.pitch.value);
      const sign = pitchNum > 0 ? "+" : "";
      ui.pitchValue.textContent = `${sign}${pitchNum.toFixed(1)} st`;
    };
    ui.speed.addEventListener("input", syncDspLabels);
    ui.pitch.addEventListener("input", syncDspLabels);
    ui.dspResetBtn.addEventListener("click", () => {
      ui.speed.value = "1.00";
      ui.pitch.value = "0";
      syncDspLabels();
    });
    syncDspLabels();

    ui.useRvc.addEventListener("change", () => {
      ui.rvcOptions.hidden = !ui.useRvc.checked;
    });

    ui.generateBtn.addEventListener("click", () => handleSynthesize(ui, state));

    connectBackend(ui, state);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})(window);

/**
 * llama.cpp provider for pi.
 *
 * Auto-discovers models from a running `llama-server` and
 * registers them under the `llama-cpp` provider.
 *
 * Usage: `pi install github.com/huggingface/pi-llama`
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { Compile } from "typebox/compile";
import { Loader, truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";

const PROVIDER_ID = "llama-cpp";
const DEFAULT_BASE_URL = "http://localhost:9931/v1";
// Last-resort fallback when the router reports no context size at all.
const DEFAULT_CONTEXT_WINDOW = 8192;
const PROPS_TIMEOUT_MS = 120_000;

const ModelsResponseSchema = Type.Object({
	models: Type.Optional(
		Type.Array(
			Type.Object({
				name: Type.Optional(Type.String()),
				model: Type.Optional(Type.String()),
				capabilities: Type.Optional(Type.Array(Type.String())),
			}),
		),
	),
	data: Type.Optional(
		Type.Array(
			Type.Object({
				id: Type.String(),
				aliases: Type.Optional(Type.Array(Type.String())),
				status: Type.Optional(
					Type.Object({
						value: Type.Optional(
							Type.Union([
								Type.Literal("unloaded"),
								Type.Literal("loading"),
								Type.Literal("loaded"),
								Type.Literal("sleeping"),
								Type.Literal("unknown"),
							]),
						),
						// Launch arguments of the model's server process; preset entries
						// carry their flags (e.g. --ctx-size) here.
						args: Type.Optional(Type.Array(Type.String())),
					}),
				),
				architecture: Type.Optional(
					Type.Object({
						input_modalities: Type.Optional(Type.Array(Type.String())),
					}),
				),
				meta: Type.Optional(
					Type.Object({
						n_ctx: Type.Optional(Type.Number()),
						n_ctx_train: Type.Optional(Type.Number()),
						n_params: Type.Optional(Type.Number()),
					}),
				),
				// Trained context length; the router reports it for models that are not
				// loaded (loaded models report the runtime size in meta.n_ctx).
				context_length: Type.Optional(Type.Number()),
			}),
		),
	),
});

const validateModelsResponse = Compile(ModelsResponseSchema);

const PropsResponseSchema = Type.Object({
	default_generation_settings: Type.Optional(
		Type.Object({
			n_ctx: Type.Optional(Type.Number()),
		}),
	),
	chat_template: Type.Optional(Type.String()),
	build_info: Type.Optional(Type.String()),
	// Effort levels the template renders distinctly, computed by the server by
	// executing the compiled template (lowest to highest).
	chat_template_caps: Type.Optional(
		Type.Object({
			supports_reasoning_effort: Type.Optional(Type.Boolean()),
			reasoning_effort_levels: Type.Optional(Type.Array(Type.String())),
		}),
	),
});

const validatePropsResponse = Compile(PropsResponseSchema);

// SSE event types for model loading progress
type ApiModelLoadStage = "text_model" | "spec_model" | "mmproj_model";

type ApiModelsSseProgress = {
	stages: ApiModelLoadStage[];
	current: ApiModelLoadStage;
	value: number;
};

type ApiModelsSseData = {
	status: string;
	progress?: ApiModelsSseProgress;
	exit_code?: number;
};

type ApiModelsSseEvent = {
	model: string;
	event: string;
	data: ApiModelsSseData;
};

type SseMessage = { event: string | null; data: string };

/**
 * Server-sent events decoder: lines end with LF, CRLF or CR and a blank line
 * ends an event. Only new text is scanned and an incomplete line is read once
 * when it ends, so parsing stays linear in event size. Mirrors
 * @earendil-works/pi-ai/utils/sse, which extension imports cannot reach.
 */
class SseDecoder {
	private readonly decoder = new TextDecoder();
	/** The incomplete last line. */
	private pendingLine = "";
	/** The last text ended with CR, so a leading LF of the next text completes that CRLF. */
	private skipLeadingLf = false;
	private event: string | null = null;
	private data: string[] = [];

	/** Returns the events completed by the next bytes. */
	push(bytes: Uint8Array): SseMessage[] {
		return this.decodeText(this.decoder.decode(bytes, { stream: true }));
	}

	/** Ends the stream and returns remaining events, including one that ended without a blank line. */
	end(): SseMessage[] {
		const events = this.decodeText(this.decoder.decode());
		if (this.pendingLine) {
			this.decodeLine(this.pendingLine);
		}
		this.pendingLine = "";
		this.skipLeadingLf = false;
		const last = this.flush();
		if (last) {
			events.push(last);
		}
		return events;
	}

	private decodeText(text: string): SseMessage[] {
		const events: SseMessage[] = [];
		let start = this.skipLeadingLf && text.startsWith("\n") ? 1 : 0;
		if (text.length > 0) {
			this.skipLeadingLf = false;
		}
		for (let i = start; i < text.length; i++) {
			const char = text[i];
			if (char !== "\r" && char !== "\n") {
				continue;
			}
			const event = this.decodeLine(this.pendingLine + text.slice(start, i));
			if (event) {
				events.push(event);
			}
			this.pendingLine = "";
			if (char === "\r") {
				if (i + 1 === text.length) {
					this.skipLeadingLf = true;
				} else if (text[i + 1] === "\n") {
					i++;
				}
			}
			start = i + 1;
		}
		this.pendingLine += text.slice(start);
		return events;
	}

	private decodeLine(line: string): SseMessage | undefined {
		if (line === "") {
			return this.flush();
		}
		const colon = line.indexOf(":");
		const field = colon === -1 ? line : line.slice(0, colon);
		let value = colon === -1 ? "" : line.slice(colon + 1);
		if (value.startsWith(" ")) {
			value = value.slice(1);
		}
		if (field === "event") {
			this.event = value;
		} else if (field === "data") {
			this.data.push(value);
		}
		return undefined;
	}

	private flush(): SseMessage | undefined {
		if (!this.event && this.data.length === 0) {
			this.event = null;
			return undefined;
		}
		const message: SseMessage = { event: this.event, data: this.data.join("\n") };
		this.event = null;
		this.data = [];
		return message;
	}
}

const MODEL_LOAD_STAGE_LABELS: Record<ApiModelLoadStage, string> = {
	text_model: "Loading weights",
	spec_model: "Loading draft",
	mmproj_model: "Loading projector",
};

type LlamaModel = NonNullable<Parameters<ExtensionAPI["registerProvider"]>[1]["models"]>[number];
type ExtensionCtx = Parameters<Parameters<ExtensionAPI["on"]>[1]>[1];

// llama.cpp template thinking is boolean, so expose Pi's default off/medium toggle only.
const TEMPLATE_THINKING_LEVEL_MAP = {
	minimal: null,
	low: null,
	high: null,
	xhigh: null,
} satisfies NonNullable<LlamaModel["thinkingLevelMap"]>;

// Templates that read a `reasoning_effort` kwarg implement graded thinking.
// llama-server forwards the value as the template kwarg and turns "off" into
// enable_thinking=false.
const EFFORT_THINKING_LEVEL_MAP = {
	off: "off",
	minimal: null,
	low: "low",
	medium: "medium",
	high: "high",
	xhigh: "xhigh",
} satisfies NonNullable<LlamaModel["thinkingLevelMap"]>;

// Pi thinking levels mapped onto a template's allowlist; "off" is always kept
// (llama-server intercepts it before the template sees it).
const EFFORT_LEVEL_KEYS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;

// Restrict the level map to an allowlist; levels outside it are hidden by Pi.
function restrictedEffortThinkingLevelMap(allowed: ReadonlySet<string>) {
	const pick = (level: (typeof EFFORT_LEVEL_KEYS)[number]): string | null =>
		[...allowed].find((value) => value.toLowerCase() === level) ?? null;
	return {
		off: "off",
		minimal: pick("minimal"),
		low: pick("low"),
		medium: pick("medium"),
		high: pick("high"),
		xhigh: pick("xhigh"),
		max: pick("max"),
	} satisfies Record<(typeof EFFORT_LEVEL_KEYS)[number] | "off", string | null>;
}

// Minimal shape needed to update both registered models and Pi's active model snapshot.
type MutableModelMetadata = {
	reasoning: boolean;
	thinkingLevelMap?: LlamaModel["thinkingLevelMap"];
	compat?: LlamaModel["compat"];
	contextWindow: number;
	maxTokens: number;
};

// Mark a model as using llama.cpp's chat_template_kwargs.enable_thinking control.
function applyTemplateThinkingSupport(model: MutableModelMetadata): void {
	model.reasoning = true;
	model.thinkingLevelMap = TEMPLATE_THINKING_LEVEL_MAP;
	model.compat = {
		...model.compat,
		// Despite the Pi enum name, this sends llama.cpp's generic
		// chat_template_kwargs.enable_thinking payload, not a Qwen-only option.
		thinkingFormat: "qwen-chat-template",
	};
}

// Mark a model as using graded thinking via the top-level OpenAI
// reasoning_effort field, which llama-server validates and forwards to the
// template. allowedEfforts hides Pi levels outside the template's allowlist.
function applyEffortThinkingSupport(
	model: MutableModelMetadata,
	allowedEfforts?: ReadonlySet<string> | null,
): void {
	model.reasoning = true;
	model.thinkingLevelMap = allowedEfforts
		? restrictedEffortThinkingLevelMap(allowedEfforts)
		: EFFORT_THINKING_LEVEL_MAP;
	// This provider is always openai-completions, but the model compat type is a
	// union over all APIs, so cast the built object. Clear kwargs-based thinking
	// config from a previous discovery so only the top-level field is sent.
	model.compat = {
		...model.compat,
		thinkingFormat: undefined,
		chatTemplateKwargs: undefined,
		supportsReasoningEffort: true,
	} as LlamaModel["compat"];
}

// Pi invalidates a captured ctx when the session is replaced (e.g. new_session in
// RPC mode). Any later ctx access then throws this error. Background work started
// before the replacement should treat it as "session gone" and stop quietly.
function isStaleContextError(error: unknown): boolean {
	return error instanceof Error && error.message.includes("stale after session replacement");
}

// A captured ctx throws on any ui access once the session is replaced. Background
// work (SSE stream, /props) outlives the session, so route its notifications
// through here: a stale error means "session gone" and is swallowed, anything
// else still warns. A raw ctx.ui.notify in a catch block would crash pi.
function notify(
	ctx: ExtensionCtx | undefined,
	message: string,
	type?: "info" | "warning" | "error",
): void {
	try {
		ctx?.ui.notify(message, type);
	} catch (error) {
		if (!isStaleContextError(error)) {
			console.warn(message);
		}
	}
}

// The context size the router launched a model with, taken from its server
// args (preset entries carry their flags here).
function configuredContextWindow(args: readonly string[] | undefined): number | undefined {
	if (!args) {
		return undefined;
	}
	for (let index = 0; index < args.length - 1; index++) {
		const flag = args[index];
		if (flag !== "--ctx-size" && flag !== "-c" && flag !== "-ctx") {
			continue;
		}
		const contextWindow = Number(args[index + 1]);
		if (Number.isSafeInteger(contextWindow) && contextWindow > 0) {
			return contextWindow;
		}
	}
	return undefined;
}

// llama.cpp answers errors as JSON with an "error" object (or string); surface
// its message instead of a bare HTTP status.
async function responseError(response: Response, fallback: string): Promise<string> {
	try {
		const payload: unknown = await response.json();
		if (typeof payload === "object" && payload !== null) {
			const error = (payload as { error?: unknown }).error;
			if (typeof error === "string" && error) {
				return error;
			}
			if (typeof error === "object" && error !== null) {
				const message = (error as { message?: unknown }).message;
				if (typeof message === "string" && message) {
					return message;
				}
			}
		}
	} catch {
		// Body is not JSON; fall back to the status.
	}
	return fallback;
}

// The network-level cause of a failed fetch, which fetch's generic "fetch
// failed" message hides (e.g. connect ECONNREFUSED 127.0.0.1:9931).
function connectionErrorDetail(error: unknown): string {
	const cause = error instanceof Error ? (error as Error & { cause?: unknown }).cause : undefined;
	if (cause instanceof Error && cause.message) {
		return cause.message;
	}
	if (
		cause &&
		typeof cause === "object" &&
		"code" in cause &&
		typeof (cause as { code?: unknown }).code === "string"
	) {
		return (cause as { code: string }).code;
	}
	return error instanceof Error ? error.message : String(error);
}

export default async function (pi: ExtensionAPI) {
	let currentModels: LlamaModel[] = [];

	const baseUrl = (process.env.LLAMA_BASE_URL ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
	// Router endpoints (/models, /props, /models/sse) live outside /v1.
	const serverRoot = baseUrl.replace(/\/v1$/, "");
	const apiKey = process.env.LLAMA_API_KEY ?? "no-key";
	const authHeaders = { Authorization: `Bearer ${apiKey}` };

	// Fetch from the router with auth headers, naming the server and the
	// network-level cause when the connection fails instead of a bare
	// "fetch failed".
	async function fetchServer(path: string, init?: RequestInit): Promise<Response> {
		try {
			return await fetch(`${serverRoot}${path}`, { ...init, headers: authHeaders });
		} catch (error) {
			// Aborted requests are intentional; only connection failures get the wrapped message.
			if (init?.signal?.aborted) {
				throw error;
			}
			throw new Error(`Could not reach llama.cpp server at ${serverRoot}: ${connectionErrorDetail(error)}`, {
				cause: error,
			});
		}
	}

	pi.registerCommand("llama-version", {
		description: "Get build info of llama.cpp server",
		handler: async (_args, ctx) => {
			const response = await fetchServer("/props");
			if (!response.ok) {
				ctx.ui.notify(
					`[llama-cpp] /props: ${await responseError(response, `HTTP ${response.status}`)}`,
					"error",
				);
				return;
			}

			const data: unknown = await response.json();
			if (!validatePropsResponse.Check(data)) {
				const errors = [...validatePropsResponse.Errors(data)]
					.map((e) => `${"path" in e ? e.path : ""} ${e.message}`)
					.join("; ");
				ctx.ui.notify(`[llama-cpp] invalid /props response: ${errors}`, "error");
				return;
			}

			const match = data.build_info?.match(/^b([a-zA-Z0-9]+)-([a-zA-Z0-9]+)$/);

			if (match && match.length === 3) {
				ctx.ui.notify(`Build number: ${match[1]}, Commit hash: ${match[2]}`, "info");
			} else {
				ctx.ui.notify(`Malformed build info: ${data.build_info}`, "warning");
			}
		},
	});

	async function refreshProvider(): Promise<void> {
		try {
			const response = await fetchServer("/models");
			if (!response.ok) {
				console.warn(
					`[llama-cpp] ${baseUrl}/models: ${await responseError(response, `HTTP ${response.status}`)}`,
				);
				return;
			}

			const payload: unknown = await response.json();
			if (!validateModelsResponse.Check(payload)) {
				const errors = [...validateModelsResponse.Errors(payload)]
					.map((e) => `${"path" in e ? e.path : ""} ${e.message}`)
					.join("; ");
				console.warn(`[llama-cpp] invalid /models response: ${errors}`);
				return;
			}

			const previousById = new Map(currentModels.map((m) => [m.id, m]));

			const capabilitiesById = new Map<string, string[]>();

			for (const listedModel of payload.models ?? []) {
				const capabilities = listedModel.capabilities ?? [];

				if (listedModel.model) {
					capabilitiesById.set(listedModel.model, capabilities);
				}
				if (listedModel.name) {
					capabilitiesById.set(listedModel.name, capabilities);
				}
			}

			currentModels = (payload.data ?? []).map((model) => {
				const previous = previousById.get(model.id);
				const isLoaded = model.status?.value === "loaded";
				const modalities =
					model.architecture?.input_modalities ??
					(capabilitiesById.get(model.id)?.includes("multimodal") ? ["text", "image"] : ["text"]);

				const input = modalities.filter(
					(m): m is "text" | "image" => m === "text" || m === "image",
				);
				const suffixes: string[] = [];
				if (input.includes("image")) {
					suffixes.push("(image)");
				}
				if (isLoaded) {
					suffixes.push("(loaded)");
				}
				// Runtime context (loaded models report it), then the size the router
				// launched the model with, then what a previous refresh saw, then the
				// trained context the router reports for unloaded models.
				const runtimeContext = model.meta?.n_ctx;
				const trainedContext = model.meta?.n_ctx_train ?? model.context_length;
				const contextWindow =
					(runtimeContext !== undefined && runtimeContext > 0 ? runtimeContext : undefined) ??
					configuredContextWindow(model.status?.args) ??
					previous?.contextWindow ??
					(trainedContext !== undefined && trainedContext > 0 ? trainedContext : undefined) ??
					DEFAULT_CONTEXT_WINDOW;
				const displayName = model.aliases?.[0] || model.id;
				return {
					id: model.id,
					name: suffixes.length > 0 ? `${displayName} ${suffixes.join(" ")}` : displayName,
					// /v1/models does not include /props-discovered capabilities, so preserve
					// template thinking metadata across refreshes.
					reasoning: previous?.reasoning ?? false,
					thinkingLevelMap: previous?.thinkingLevelMap,
					input,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow,
					maxTokens: contextWindow,
					compat: previous?.compat,
					status: model.status,
				} as LlamaModel;
			});

			if (currentModels.length === 0) {
				console.warn(`[llama-cpp] no models returned from ${baseUrl}/models`);
				return;
			}

			// Track which model is currently loaded on the server
			const loadedModel = currentModels.find((m) => m.status?.value === "loaded");
			currentlyLoadedModel = loadedModel?.id ?? null;

			pi.registerProvider(PROVIDER_ID, {
				name: "llama.cpp",
				baseUrl,
				apiKey,
				api: "openai-completions",
				models: currentModels,
			});
		} catch (error) {
			console.warn(`[llama-cpp] failed to reach ${baseUrl}/models: ${(error as Error).message}`);
		}
	}

	const discoveredMetadata = new Set<string>();
	const pendingMetadata = new Set<string>();
	let currentlyLoadedModel: string | null = null;
	let statusTimeout: ReturnType<typeof setTimeout> | undefined;
	let sseAbortController: AbortController | null = null;
	let propsAbortController: AbortController | null = null;

	function clearFooterStatusTimeout(): void {
		if (statusTimeout !== undefined) {
			clearTimeout(statusTimeout);
			statusTimeout = undefined;
		}
	}

	// Connect to SSE stream for model loading progress
	async function connectToLoadingProgress(
		modelId: string,
		ctx: ExtensionCtx,
		loader: Loader,
	): Promise<void> {
		// Close any existing SSE connection
		if (sseAbortController) {
			sseAbortController.abort();
			sseAbortController = null;
		}

		sseAbortController = new AbortController();
		const signal = sseAbortController.signal;

		try {
			const response = await fetchServer("/models/sse", { signal });

			if (!response.ok) {
				if (response.status !== 404) {
					ctx?.ui.notify(
						`[llama-cpp] loading progress: ${await responseError(response, `HTTP ${response.status}`)}`,
						"warning",
					);
				}
				return;
			}

			const reader = response.body?.getReader();
			if (!reader) {
				return;
			}

			// Returns false when the load failed and the stream should stop.
			const processEvent = (data: string): boolean => {
				if (!data) {
					return true;
				}

				let stop = false;
				try {
					const sseEvent: ApiModelsSseEvent = JSON.parse(data);

					// Process status events for all models to keep discoveredMetadata and
					// currentlyLoadedModel in sync.
					if (
						sseEvent.event === "model_status" ||
						sseEvent.event === "status_change" ||
						sseEvent.event === "status_update"
					) {
						const status = sseEvent.data.status;

						if (status === "unloaded") {
							discoveredMetadata.delete(sseEvent.model);
							if (currentlyLoadedModel === sseEvent.model) {
								currentlyLoadedModel = null;
							}
						}
						if (status === "loaded") {
							currentlyLoadedModel = sseEvent.model;
						}
					}

					// Progress UI is only for the model we're actively loading
					if (sseEvent.model === modelId) {
						const currentModel = currentModels.find((m) => m.id === sseEvent.model);
						const displayName = currentModel?.name.split(" ")[0] || sseEvent.model;
						const progress = sseEvent.data.progress;

						if (sseEvent.data.exit_code && sseEvent.data.exit_code !== 0) {
							ctx?.ui.setWidget(PROVIDER_ID, [
								ctx?.ui.theme.fg("error", "[llama.cpp] ") +
									ctx?.ui.theme.fg(
										"text",
										`${displayName}:  failed (exit ${sseEvent.data.exit_code})`,
									),
							]);
							sseAbortController?.abort();
							stop = true;
						}

						if (sseEvent.data.status === "loading" && progress) {
							const stageLabel = progress.current
								? MODEL_LOAD_STAGE_LABELS[progress.current] || progress.current
								: "Loading";
							const progressPercent = Math.round(progress.value * 100);
							loader?.setMessage(`${displayName}: ${stageLabel} (${progressPercent}%)`);
						}
					}
				} catch {
					// Ignore malformed events; a catalog refresh stays authoritative.
				}
				return !stop;
			};

			const sse = new SseDecoder();
			while (!signal.aborted) {
				const { done, value } = await reader.read();
				if (done) {
					for (const message of sse.end()) {
						if (!processEvent(message.data)) {
							break;
						}
					}
					break;
				}

				for (const message of sse.push(value)) {
					if (!processEvent(message.data)) {
						break;
					}
				}
			}
		} catch (error) {
			// Suppress errors from intentionally-aborted SSE connections and from a
			// stale ctx (session was replaced while streaming).
			const msg = (error as Error).message;
			if (
				isStaleContextError(error) ||
				(signal.aborted && (error instanceof DOMException || msg === "terminated"))
			) {
				return;
			}
			notify(ctx, `[llama-cpp] SSE error: ${msg}`, "warning");
		} finally {
			sseAbortController = null;
		}
	}

	async function discoverModelMetadata(
		modelId: string,
		ctx?: ExtensionCtx,
		autoload = true,
		timeoutMs = PROPS_TIMEOUT_MS,
		selectedModel?: MutableModelMetadata,
	): Promise<void> {
		const model = currentModels.find((m) => m.id === modelId);
		if (!model) {
			return;
		}
		const displayName = model.name.split(" ")[0];
		// Use tracked state instead of stale currentModels status.
		const isLoaded = currentlyLoadedModel === modelId;

		if (discoveredMetadata.has(modelId)) {
			// If discovered but no longer loaded, clear cache and fall through to reload.
			if (!isLoaded) {
				discoveredMetadata.delete(modelId);
			} else {
				// Copy cached metadata into the selected model snapshot.
				if (selectedModel) {
					selectedModel.contextWindow = model.contextWindow;
					selectedModel.maxTokens = model.maxTokens;
					// Skip thinking metadata when the snapshot already has it, so a
					// user modelOverrides config on the active model is preserved.
					if (model.reasoning && !selectedModel.reasoning) {
						selectedModel.reasoning = model.reasoning;
						selectedModel.thinkingLevelMap = model.thinkingLevelMap;
						selectedModel.compat = model.compat;
					}
				}
				return;
			}
		}
		if (pendingMetadata.has(modelId)) {
			return;
		}

		pendingMetadata.add(modelId);
		// Cancel any pending clear timeout from a previous model load.
		clearFooterStatusTimeout();
		// Abort any in-flight /props request from a previous model.
		if (propsAbortController) {
			propsAbortController.abort();
		}
		propsAbortController = new AbortController();
		const timer = setTimeout(() => propsAbortController.abort(), timeoutMs);
		const shouldAutoload = autoload && !isLoaded;
		const propsPath = `/props?model=${encodeURIComponent(modelId)}&autoload=${shouldAutoload}`;
		const clearFooterStatusLater = () => {
			clearFooterStatusTimeout();
			statusTimeout = setTimeout(() => {
				statusTimeout = undefined;
				ctx?.ui.setWidget(PROVIDER_ID, undefined);
			}, 8000);
		};

		try {
			if (shouldAutoload && ctx) {
				let loader = null;
				ctx.ui.setWidget(PROVIDER_ID, (ui, theme) => {
					const prefix = theme.fg("accent", " [llama.cpp]");
					const prefixWidth = visibleWidth(" [llama.cpp]");
					loader = new Loader(
						ui,
						(s) => theme.fg("accent", s),
						(t) => theme.fg("text", t),
						`${displayName}: Loading...`,
					);
					return {
						dispose: () => loader?.stop(),
						render: (width: number) => {
							const [_, line] = loader.render(width - prefixWidth);
							return [prefix + truncateToWidth(line, width - prefixWidth)];
						},
					};
				});
				// Start SSE connection to monitor loading progress
				void connectToLoadingProgress(modelId, ctx, loader);
			}

			const response = await fetchServer(propsPath, { signal: propsAbortController.signal });
			if (!response.ok) {
				// 500 during autoload is expected when the server cancels a load to start
				// another model. Suppress the notification for that case.
				if (!(shouldAutoload && response.status === 500)) {
					ctx?.ui.notify(
						`[llama-cpp] /props for ${modelId}: ${await responseError(response, `HTTP ${response.status}`)}`,
						"error",
					);
				}
				return;
			}
			const data: unknown = await response.json();
			if (!validatePropsResponse.Check(data)) {
				const errors = [...validatePropsResponse.Errors(data)]
					.map((e) => `${"path" in e ? e.path : ""} ${e.message}`)
					.join("; ");
				ctx?.ui.notify(`[llama-cpp] invalid /props response for ${modelId}: ${errors}`, "error");
				return;
			}
			const nCtx = data.default_generation_settings?.n_ctx;
			let updated = false;
			let loadedFooterStatus = shouldAutoload ? `[llama.cpp] ${displayName} loaded` : undefined;
			if (typeof nCtx === "number" && nCtx > 0) {
				model.contextWindow = nCtx;
				model.maxTokens = nCtx;
				loadedFooterStatus = `[llama.cpp] ${displayName} loaded with ctx ${nCtx} tokens`;
				updated = true;
			}
			if (selectedModel) {
				selectedModel.contextWindow = model.contextWindow;
				selectedModel.maxTokens = model.maxTokens;
			}
			const template = data.chat_template ?? "";
			const caps = data.chat_template_caps;
			const allowedEfforts =
				caps?.supports_reasoning_effort && caps.reasoning_effort_levels?.length
					? new Set(caps.reasoning_effort_levels)
					: null;
			if (template.includes("enable_thinking") || allowedEfforts) {
				// Templates that also read reasoning_effort get graded thinking;
				// everything else falls back to the boolean enable_thinking toggle.
				const applyThinkingSupport = (target: MutableModelMetadata): void => {
					if (template.includes("reasoning_effort") || allowedEfforts) {
						applyEffortThinkingSupport(target, allowedEfforts);
					} else {
						applyTemplateThinkingSupport(target);
					}
				};
				applyThinkingSupport(model);
				// Only sync into the active model snapshot when it has no thinking
				// config yet (e.g. selected before discovery finished). A snapshot
				// that is already reasoning-enabled may carry a user modelOverrides
				// config that must not be clobbered.
				if (selectedModel && !selectedModel.reasoning) {
					applyThinkingSupport(selectedModel);
					if (pi.getThinkingLevel() === "off") {
						pi.setThinkingLevel("medium");
					}
				}
				updated = true;
			}
			discoveredMetadata.add(modelId);
			if (shouldAutoload) {
				currentlyLoadedModel = modelId;
			}
			if (loadedFooterStatus && ctx && !isLoaded) {
				const prefix = ctx.ui.theme.fg("success", "[llama.cpp] ✓");
				ctx.ui.setWidget(PROVIDER_ID, [
					prefix +
						ctx.ui.theme.fg(
							"text",
							` ${displayName}: Loaded` + (nCtx ? ` with context ${nCtx} tokens` : ""),
						),
				]);
				clearFooterStatusLater();
			}
			if (!updated) {
				return;
			}
			pi.registerProvider(PROVIDER_ID, {
				name: "llama.cpp",
				baseUrl,
				apiKey,
				api: "openai-completions",
				models: currentModels,
			});
		} catch (error) {
			const err = error as Error;
			// Suppress notification for aborted requests (model was switched) and for a
			// stale ctx (session was replaced while awaiting) — both are expected.
			if (err.name !== "AbortError" && !isStaleContextError(err)) {
				notify(ctx, `[llama-cpp] /props for ${modelId} failed: ${err.message}`, "error");
			}
		} finally {
			clearTimeout(timer);
			pendingMetadata.delete(modelId);
			propsAbortController = null;
			// Stop SSE connection when done
			if (sseAbortController) {
				sseAbortController.abort();
				sseAbortController = null;
			}
		}
	}

	await refreshProvider();

	pi.on("input", async (event) => {
		const trimmed = event.text.trim().toLowerCase();
		if (trimmed === "/model") {
			await refreshProvider();
		}
	});

	pi.on("model_select", (event, ctx) => {
		if (event.model.provider !== PROVIDER_ID) {
			return;
		}
		void discoverModelMetadata(event.model.id, ctx, true, PROPS_TIMEOUT_MS, event.model);
	});

	// Discover metadata for the active model as soon as the session starts, so
	// thinking levels are available before the first prompt. The
	// before_provider_request path still covers sessions that start without a
	// model and models selected later.
	pi.on("session_start", (_event, ctx) => {
		const model = ctx.model;
		if (model?.provider === PROVIDER_ID) {
			void discoverModelMetadata(model.id, ctx, true, PROPS_TIMEOUT_MS, model);
		}
	});

	// Discover /props for already-active models because re-selecting them does not emit model_select.
	pi.on("before_agent_start", async (_event, ctx) => {
		try {
			if (ctx.model?.provider === PROVIDER_ID) {
				await discoverModelMetadata(ctx.model.id, ctx, true, PROPS_TIMEOUT_MS, ctx.model);
			}
		} catch (error) {
			// Session was replaced as the request fired; nothing to discover.
			if (!isStaleContextError(error)) {
				throw error;
			}
		}
	});

	pi.on("session_shutdown", () => {
		clearFooterStatusTimeout();
		// Stop in-flight /props and SSE so they don't resume against a stale ctx.
		propsAbortController?.abort();
		sseAbortController?.abort();
	});
}

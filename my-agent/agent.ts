import {
  GoogleGenAI,
  Type,
  type Content,
  type FunctionDeclaration,
  type Part,
} from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const MODEL = process.env.GEMINI_MODEL ?? "gemini-4-hydrogen";
// MODELS
// gemini-2.0-flash-lite
// gemini-3.5-flash-lite
// gemini-4-hydrogen
// gemini-3.8-flash

// 1. describe the tools to the model
const getTime: FunctionDeclaration = {
  name: "get_time",
  description: "get the current date and time in ISO format",
  parameters: { type: Type.OBJECT, properties: {} },
};

// 2. the real functions that run when the model asks for a tool
const toolImpl: Record<string, (args: Record<string, unknown>) => unknown> = {
  get_time: () => new Date().toISOString(),
};

// 4. make agent retry automatically
async function withRetry<T>(fn: () => Promise<T>, tries = 5): Promise<T> {
  for (let i = 0; ; i++) {
    try {
      return await fn();
    } catch (error: any) {
      const retryable = error?.status === 503 || error?.status === 429;
      if (!retryable || i >= tries - 1) throw error;
      const wait = 2000 * 2 ** i;
      console.log(
        `gemini busy (${error.status}), retrying in ${wait / 1000}s...`,
      );
      await new Promise((r) => setTimeout(r, wait));
    }
  }
}

// 3. the agent loop
async function runAgent(task: string): Promise<string> {
  const contents: Content[] = [{ role: "user", parts: [{ text: task }] }];

  for (let step = 0; step < 10; step++) {
    const res = await withRetry(() =>
      ai.models.generateContent({
        model: MODEL,
        contents,
        config: { tools: [{ functionDeclarations: [getTime] }] },
      }),
    );

    const calls = res.functionCalls;

    // no tools required: the model is done
    if (!calls || calls.length === 0) return res.text ?? "";

    // keep the models turn in the history
    const modelTurn = res.candidates?.[0]?.content;
    if (modelTurn) contents.push(modelTurn);

    //run each requested tpp; amd send results back
    const results: Part[] = [];
    for (const call of calls) {
      const fn = toolImpl[call.name ?? ""];
      let output: unknown;
      try {
        output = fn ? await fn(call.args ?? {}) : `unknown tool: ${call.name}`;
      } catch (error) {
        output = `tool error: ${String(error)}`; // let model see and recover
      }
      results.push({
        functionResponse: { name: call.name, response: { result: output } },
      });
    }
    contents.push({ role: "user", parts: results });
  }
  return "stopped: too many steps.";
}

console.log(await runAgent("what time is it?"));

// npx tsx agent.ts

import {
  GoogleGenAI,
  Type,
  type Content,
  type FunctionDeclaration,
  type Part,
} from "@google/genai";
import readline from "node:readline/promises";
import { stdin, stdout } from "node:process";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
// const MODEL = process.env.GEMINI_MODEL ?? "gemini-4-hydrogen";
const MODELS = [
  "gemini-4-hydrogen",
  "gemini-2.0-flash-lite",
  "gemini-3.5-flash-lite",
  "gemini-3.8-flash",
];

let currentModel = process.env.GEMINI_MODEL ?? MODELS[0];

const rl = readline.createInterface({ input: stdin, output: stdout });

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

// 5. helpers for runAgent
const canSwitchModel = (err: any) => [503, 429, 404].includes(err?.status);

async function askForModel(): Promise<string | null> {
  const rl = readline.createInterface({ input: stdin, output: stdout });
  try {
    while (true) {
      console.log(`\n"${currentModel}" is unavailable. available models:`);
      MODELS.forEach((m, i) =>
        console.log(` ${i + 1}. ${m}${m === currentModel ? " (current)" : ""}`),
      );
      const answer = (
        await rl.question("enter a number to switch, or press enter to quit: ")
      ).trim();
      if (!answer) return null;
      const picked = MODELS[Number(answer) - 1];
      if (picked) return picked;
      console.log("invalid choice, try again");
    }
  } finally {
    rl.close();
  }
}

async function generate(contents: Content[]) {
  while (true) {
    try {
      return await withRetry(() =>
        ai.models.generateContent({
          model: currentModel,
          contents,
          config: { tools: [{ functionDeclarations: [getTime] }] },
        }),
      );
    } catch (error: any) {
      if (!canSwitchModel(error)) throw error;
      const next = await askForModel();
      if (!next) throw error;
      currentModel = next;
      console.log(`switched to ${currentModel}\n`);
    }
  }
}

// 3. the agent loop
async function runAgent(history: Content[], question: string): Promise<string> {
  const checkpoint = history.length;
  history.push({ role: "user", parts: [{ text: question }] });

  try {
    for (let step = 0; step < 10; step++) {
      const res = await generate(history);
      // Always store the model's turn, including its final answer, so it's remembered
      const modelTurn = res.candidates?.[0]?.content;
      if (modelTurn) history.push(modelTurn);

      const calls = res.functionCalls;
      // no tools required: the model is done
      if (!calls || calls.length === 0) return res.text ?? "";

      //run each requested tpp; amd send results back
      const results: Part[] = [];
      for (const call of calls) {
        const fn = toolImpl[call.name ?? ""];
        let output: unknown;
        try {
          output = fn
            ? await fn(call.args ?? {})
            : `unknown tool: ${call.name}`;
        } catch (error) {
          output = `tool error: ${String(error)}`; // let model see and recover
        }
        results.push({
          functionResponse: { name: call.name, response: { result: output } },
        });
      }
      history.push({ role: "user", parts: results });
    }
    return "stopped: too many steps.";
  } catch (error) {
    history.length = checkpoint;
    throw error;
  }
}

// chat loop
async function main() {
  const history: Content[] = [];
  console.log(
    'ask me anything. type "/clear" to reset memeory, "exit" to quit.\n',
  );

  while (true) {
    const question = (await rl.question("You: ")).trim();
    if (!question) continue;
    if (["exit", "quit"].includes(question.toLowerCase())) break;
    if (question === "/clear") {
      history.length = 0;
      console.log("memory cleared.\n");
      continue;
    }

    try {
      const answer = await runAgent(history, question);
      console.log(`\nagent: ${answer}`);
    } catch (error: any) {
      console.log(`\nerror: ${error?.message ?? error}\n`);
    }
  }
  rl.close();
}

await main();
// npx tsx --env-file=.env agent.ts

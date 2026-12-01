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
const MODEL = process.env.GEMINI_MODEL ?? "gemini-3.5-flash-lite";

// ---------- Tool 1: weather (calls a real web API, no key needed) ----------
const getWeather: FunctionDeclaration = {
  name: "get_weather",
  description:
    "get the current for a city. use this whenever the user asks about the weather, temperature, wind or rain.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      city: {
        type: Type.STRING,
        description: "city name, e.g. 'Mumbai' or 'London'",
      },
    },
    required: ["city"],
  },
};

async function weather(args: Record<string, unknown>) {
  const city = String(args.city ?? "").trim();
  if (!city) return "no city provided";

  // city name -> coordinates
  const geoRes = await fetch(
    `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1`,
  );
  if (!geoRes.ok) return `geocoding failed (http ${geoRes.status})`;
  const geo: any = await geoRes.json();
  const place = geo.results?.[0];
  if (!place) return `count not find a city named "${city}".`;

  // coordinates -> current weather
  const wRes = await fetch(
    `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}` +
      `&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation`,
  );
  if (!wRes.ok) return `weather lookup failed (http ${wRes.status})`;
  const w: any = await wRes.json();

  return {
    city: place.name,
    country: place.country,
    current: w.current,
    units: w.current_units,
  };
}

// ---------- Tool 2: calculator (models are unreliable at maths) ----------
const calculate: FunctionDeclaration = {
  name: "calculate",
  description:
    "do arithmatic on two numbers. use this for any maths instead of calculating yourself.",
  parameters: {
    type: Type.OBJECT,
    properties: {
      a: { type: Type.NUMBER, description: "first number" },
      b: { type: Type.NUMBER, description: "second number" },
      op: {
        type: Type.STRING,
        description: "one of: add, subtract, multiply, divide",
      },
    },
    required: ["a", "b", "op"],
  },
};

function calc(args: Record<string, unknown>) {
  const a = Number(args.a);
  const b = Number(args.b);
  switch (args.op) {
    case "add":
      return a + b;
    case "subtract":
      return a - b;
    case "multiply":
      return a * b;
    case "divide":
      return b === 0 ? "error: cannot divide by zero" : a / b;
    default:
      return `unknown operation "${args.op}". user add,subtract, multiply or divide.`;
  }
}

// ---------- Registry: tool name -> real function ----------
const declarations = [getWeather, calculate];
const toolImpl: Record<string, (args: Record<string, unknown>) => unknown> = {
  get_weather: weather,
  calculate: calc,
};

// ---------- Retry for busy servers ----------
async function withRetry<T>(fn: () => Promise<T>, tries = 5): Promise<T> {
  for (let i = 0; ; i++) {
    try {
      return await fn();
    } catch (error: any) {
      const retryable = error?.status === 503 || error?.status === 429;
      if (!retryable || i >= tries - 1) throw error;
      const wait = 2000 * 2 ** i;
      console.log(` (gemini busy, retrying in ${wait / 1000}s...)`);
      await new Promise((r) => setTimeout(r, wait));
    }
  }
}

// ---------- The agent loop ----------
async function runAgent(history: Content[], question: string): Promise<string> {
  const checkpoint = history.length;
  history.push({ role: "user", parts: [{ text: question }] });

  try {
    for (let step = 0; step < 10; step++) {
      const res = await withRetry(() =>
        ai.models.generateContent({
          model: MODEL,
          contents: history,
          config: { tools: [{ functionDeclarations: declarations }] },
        }),
      );

      const modelTurn = res.candidates?.[0]?.content;
      if (modelTurn) history.push(modelTurn);

      const calls = res.functionCalls;
      if (!calls || calls.length === 0) return res.text ?? "";

      const results: Part[] = [];
      for (const call of calls) {
        console.log(` [tool] ${call.name}(${JSON.stringify(call.args)})`); // see what the model does
        const fn = toolImpl[call.name ?? ""];
        let output: unknown;
        try {
          output = fn
            ? await fn(call.args ?? {})
            : `unknown tool: ${call.name}`;
        } catch (error) {
          output = `tool error: ${String(error)}`;
        }
        results.push({
          functionResponse: { name: call.name, response: { results: output } },
        });
      }
      history.push({ role: "user", parts: results });
    }
    return "stopped: too many steps.";
  } catch (error) {
    history.length = 0;
    throw error;
  }
}

// ---------- Chat loop ----------
const rl = readline.createInterface({ input: stdin, output: stdout });
const history: Content[] = [];
console.log('day2 agent. ask anything. type "exit" to quit.\n');

while (true) {
  const question = (await rl.question("you: ")).trim();
  if (!question) continue;
  if (["exit", "quit"].includes(question.toLowerCase())) break;
  try {
    console.log(`\nagent: ${await runAgent(history, question)}\n`);
  } catch (err: any) {
    console.log(`\nerror: ${err?.message ?? err}\n`);
  }
}
rl.close();

// npx tsx --env-file=.env agent.ts

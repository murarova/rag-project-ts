import * as readline from 'readline';
import { answerQuestion } from './ragChain.js';

export function parseArguments(): { forceRebuild: boolean } {
  const args = process.argv.slice(2);
  return {
    forceRebuild: args.includes('--force-rebuild'),
  };
}

export async function runInteractiveMode(
  ragChain: (input: { input: string }) => Promise<{ answer: string }>
): Promise<void> {
  console.log('Enter questions about the presentation and audio transcript.');
  console.log("Type 'exit' or 'quit' to stop.\n");
  
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  
  const askQuestion = () => {
    rl.question('Question: ', async (question) => {
      const trimmed = question.trim();
      if (!trimmed || ['exit', 'quit', 'q'].includes(trimmed.toLowerCase())) {
        console.log('Goodbye!');
        rl.close();
        return;
      }
      
      try {
        const response = await answerQuestion(trimmed, ragChain);
        console.log('\nAnswer:', response.answer);
        console.log();
        askQuestion();
      } catch (error: any) {
        console.log(`\nError: ${error.message}\n`);
        askQuestion();
      }
    });
  };
  
  askQuestion();
}

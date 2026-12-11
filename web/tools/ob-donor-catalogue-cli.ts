import { readFileSync } from 'node:fs';
import { buildCanonicalObDonorCatalogue } from './ob-donor-catalogue';

if (process.argv.length !== 3) {
  console.error('Usage: node ob-donor-catalogue-cli.js RECIPE.json');
  process.exit(2);
}
const request = JSON.parse(readFileSync(process.argv[2]!, 'utf8'));
console.log(JSON.stringify(buildCanonicalObDonorCatalogue(request)));

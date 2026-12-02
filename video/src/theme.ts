import {loadFont as loadSerif} from '@remotion/google-fonts/InstrumentSerif';
import {loadFont as loadSans} from '@remotion/google-fonts/Inter';
import {loadFont as loadMono} from '@remotion/google-fonts/JetBrainsMono';

export const serif = loadSerif('normal', {weights: ['400'], subsets: ['latin']}).fontFamily;
loadSerif('italic', {weights: ['400'], subsets: ['latin']});
export const sans = loadSans('normal', {weights: ['300', '400', '500', '600', '700', '800'], subsets: ['latin']}).fontFamily;
export const mono = loadMono('normal', {weights: ['400', '500', '700'], subsets: ['latin']}).fontFamily;

export const C = {
  bg: '#05070d',
  bg2: '#0a1020',
  ink: '#eef2f7',
  dim: '#8a96a8',
  faint: '#3a4456',
  brain: '#5ab0ff',
  heart: '#ff5a4e',
  breath: '#ffb547',
  sweat: '#2ee6c0',
  chance: '#7d8797',
  gold: '#ffd27a',
  violet: '#b48cff',
};
export const FPS = 30;

// Markets: live indices, heat map, breadth, sector moves, movers and the
// full S&P 500 / NASDAQ-100 constituent table - all updated from the
// real-time quote stream (the board itself lives in core/marketboard.js and
// is shared with the NIFTY 50 page).

import { initShell } from '../core/ui.js';
import { initMarketBoard } from '../core/marketboard.js';

initShell('markets');
initMarketBoard({
  region: 'us',
  exchange: 'US',
  currency: 'USD',
  indexes: { sp500: 'S&P 500', ndx100: 'NASDAQ-100' },
  tape: ['^GSPC', '^IXIC', '^NDX', '^DJI', '^RUT', '^VIX'],
  streamUniverse: true,
});

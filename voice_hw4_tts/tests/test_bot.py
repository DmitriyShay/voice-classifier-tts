import unittest
from unittest.mock import AsyncMock,Mock,patch
import bot
class BotTest(unittest.IsolatedAsyncioTestCase):
 async def test_voice_is_sent_to_server_and_class_is_returned(self):
  update=Mock();update.message.voice=Mock(duration=4,file_size=5,file_id='example');update.message.reply_text=AsyncMock()
  f=Mock()
  async def download_to_memory(buffer):buffer.write(b'VOICE')
  f.download_to_memory=download_to_memory
  context=Mock();context.bot.get_file=AsyncMock(return_value=f)
  reply=Mock();reply.raise_for_status=Mock();reply.json.return_value={'label':'urgent','transcript':'help'}
  client=Mock();client.post=AsyncMock(return_value=reply);manager=Mock();manager.__aenter__=AsyncMock(return_value=client);manager.__aexit__=AsyncMock(return_value=None)
  with patch('bot.httpx.AsyncClient',return_value=manager):await bot.voice(update,context)
  client.post.assert_awaited_once();update.message.reply_text.assert_awaited_once();self.assertIn('Срочно',update.message.reply_text.await_args.args[0])
if __name__=='__main__':unittest.main()

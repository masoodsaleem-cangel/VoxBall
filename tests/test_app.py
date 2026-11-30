"""Run: python -m unittest discover -s tests -v (no API key required)."""
import unittest
from unittest.mock import patch
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage
from app import app, build_text_chain, build_voice_chain, normalize_action


class ChainTests(unittest.TestCase):
    def test_directions(self):
        for action, dx, dy in [('LEFT',-1,0),('RIGHT',1,0),('UP',0,-1),('DOWN',0,1),('RESET',0,0),('STOP',0,0)]:
            model = RunnableLambda(lambda _, a=action: AIMessage(content=a))
            output = build_text_chain(model).invoke({'command':'test'})
            self.assertEqual(output['movement'], {'action':action,'dx':dx,'dy':dy})

    def test_unsafe_output(self):
        self.assertEqual(normalize_action('RIGHT and DOWN'), 'STOP')
        self.assertEqual(normalize_action('import os'), 'STOP')
        self.assertEqual(normalize_action(' right\n'), 'RIGHT')

    def test_voice_chain(self):
        model = RunnableLambda(lambda _: AIMessage(content='UP'))
        chain = build_voice_chain(model, lambda _: 'اوپر جاؤ')
        result = chain.invoke(('fake.webm', b'fake'))
        self.assertEqual(result['command'], 'اوپر جاؤ')
        self.assertEqual(result['movement']['action'], 'UP')

    def test_routes(self):
        client = app.test_client()
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/health').status_code, 200)
        self.assertEqual(client.post('/api/command',json={'command':''}).status_code,400)
        self.assertEqual(client.post('/api/command',data={}).status_code,400)
        with patch('app.build_text_chain',return_value=build_text_chain(RunnableLambda(lambda _: AIMessage(content='RIGHT')))):
            response=client.post('/api/command',json={'command':'go right'})
            self.assertEqual(response.json['action'],'RIGHT')

if __name__ == '__main__': unittest.main()

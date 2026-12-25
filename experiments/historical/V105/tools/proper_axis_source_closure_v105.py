"""Local transitive Python source closure, including package imports."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]


def closure(starts):
    roots=(ROOT/'src',ROOT/'tools',ROOT/'experiments',ROOT)
    def candidates(module):
        parts=module.split('.')
        for root in roots:
            path=root.joinpath(*parts)
            for value in (path.with_suffix('.py'),path/'__init__.py'):
                if value.is_file():yield value
    pending=[ROOT/n for n in starts];seen=set()
    while pending:
        path=pending.pop().resolve()
        assert path.is_relative_to(ROOT) and path.suffix=='.py' and '.secrets' not in path.parts
        assert not path.is_symlink()
        if path in seen:continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names=[]
            if isinstance(node,ast.Import):names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    base=path.parent
                    for _ in range(node.level-1):base=base.parent
                    rel=base.joinpath(*(node.module or '').split('.')) if node.module else base
                    for v in (rel.with_suffix('.py'),rel/'__init__.py'):
                        if v.is_file():pending.append(v)
                    for a in node.names:
                        v=rel/(a.name+'.py')
                        if v.is_file():pending.append(v)
                else:
                    names=[node.module] if node.module else []
                    names.extend(node.module+'.'+a.name for a in node.names if node.module and a.name!='*')
            for name in names:
                pending.extend(candidates(name))
                # Parent package initializers can themselves import helpers.
                for k in range(1,len(name.split('.'))):
                    for root in roots:
                        init=root.joinpath(*name.split('.')[:k])/'__init__.py'
                        if init.is_file():pending.append(init)
    return sorted(str(p.relative_to(ROOT)) for p in seen)

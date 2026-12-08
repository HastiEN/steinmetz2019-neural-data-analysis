function final_audit_late_vispm_native(stage)
% Supplementary extended-window model, separate from the original pre-move test.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit','late_vispm');
addpath(fullfile(root,'references','glmnet_matlab'));opts=glmnetSet(struct('alpha',.5,'lambda',.5));
folders=dir(fullfile(base,'*','bank.mat'));groups={'Action','Choice'};
if stage==1;bases=load(fullfile(base,'bases.mat'));elseif stage==2;bases=load(fullfile(base,'exclusion.mat'));else;bases=load(fullfile(base,'residual_bases.mat'));end
for si=1:numel(folders)
 folder=folders(si).folder;d=load(fullfile(folder,'bank.mat'));odd=logical(d.discovery(:));tid=d.trial_id(:);
 if stage==1
  Z=full(d.A*bases.Bfull);Y=double(d.Y);ev=logical(d.eval_full(:));
  [score,rank,cv]=crossvalidate(Z,Y,odd,tid,ev,min(50,size(Z,2)),5,2600+si,opts);
  W=fitall(Z(odd,:),Y(odd,:),opts);
  for j=1:size(W,2);W(rank(j)+1:end,j)=0;end
  K=bases.Bfull*W;cluster_ids=d.cluster_ids;
  save(fullfile(folder,'full.mat'),'score','rank','cv','K','W','cluster_ids','-v7');
 elseif stage==2
  f=load(fullfile(folder,'full.mat'));good=f.score>=.02;Y=double(d.Y(:,good));cluster_ids=d.cluster_ids(good);
  for gi=1:2
   name=groups{gi};Z=full(d.A(:,bases.(['keep_' name])+1)*bases.(['Bno_' name]));
   W=fitall(Z(odd,:),Y(odd,:),opts);R=single(Y-Z*W);
   save(fullfile(folder,['residual_' name '.mat']),'R','cluster_ids','-v7');
  end
 else
  for gi=1:2
   name=groups{gi};r=load(fullfile(folder,['residual_' name '.mat']));R=double(r.R);
   Z=full(d.A(:,bases.(['test_' name])+1)*bases.(['Btest_' name]));
   [score,rank,cv]=crossvalidate(Z,R,odd,tid,logical(d.eval_late(:)),size(Z,2),10,9600+si,opts);
   W=fitall(Z(odd,:),R(odd,:),opts);cluster_ids=r.cluster_ids;
   save(fullfile(folder,['nested_' name '.mat']),'score','rank','cv','W','cluster_ids','-v7');
  end
 end
 fprintf('Supplementary late VISpm stage %d, %d/%d: %s\n',stage,si,numel(folders),folder);
end
end
function W=fitall(Z,Y,opts)
W=zeros(size(Z,2),size(Y,2));
for j=1:size(Y,2)
 if var(Y(:,j))<1e-10;continue;end
 fit=glmnet(Z,Y(:,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));W(:,j)=coef(2:end);
end
end
function [score,rank,cv]=crossvalidate(Z,Y,odd,tid,ev,nr,nfold,seed,opts)
uids=unique(tid(odd));rng(seed,'twister');perm=randperm(numel(uids));folds=zeros(numel(uids),1);folds(perm)=mod(0:numel(uids)-1,nfold)+1;
nu=size(Y,2);psum=zeros(nr,nu);pss=psum;py=psum;eval=odd&ev;N=sum(eval);sy=sum(Y(eval,:),1);ssy=sum(Y(eval,:).^2,1);
for f=1:nfold
 tr=odd&ismember(tid,uids(folds~=f));te=eval&ismember(tid,uids(folds==f));
 ztr=Z(tr,:);zte=Z(te,1:nr);ytr=Y(tr,:);yte=Y(te,:);G=zte'*zte;sumZ=sum(zte,1)';cross=zte'*yte;
 for j=1:nu
  if var(ytr(:,j))<1e-10;continue;end
  fit=glmnet(ztr,ytr(:,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));w=coef(2:nr+1);
  psum(:,j)=psum(:,j)+cumsum(w.*sumZ);py(:,j)=py(:,j)+cumsum(w.*cross(:,j));
  pss(:,j)=pss(:,j)+diag(cumsum(cumsum(G.*(w*w'),1),2));
 end
end
denom=ssy-sy.^2/N;cv=1-((ssy+pss-2*py)-(sy-psum).^2/N)./denom;cv(:,denom<1e-10)=0;
[score,rank]=max(cv,[],1);
end
